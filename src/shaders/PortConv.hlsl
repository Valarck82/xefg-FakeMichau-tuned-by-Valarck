// The network port's int8 3x3 convolutions on wave matrices (dev/wmma/free.hlsl with the input tensor as a UAV: the
// port's activation buffers only ever are UAVs, so they need no state transitions between layers)
//
// Tensors: [C / 16][H + 2][WP][16] bytes, channel blocks of 16, with a zero halo (row 0, row H + 1, column 0,
// columns W + 1 ..), so pixel (x, y) is at column x + 1, row y + 1 and no tap needs a bounds check. Stride-S convs read
// input pixel S * x + tap.
// Weights: 256-byte tiles [oc / 16][tap][ic / 16], row major (16 output channels x 16 input channel bytes).
// Params: int2 per output channel (bias, negative scale).
//
// C (16 oc x 16 px) += A (weights, 16 oc x 16 ic) x B (activations, 16 ic x 16 px). Both operands are 256 contiguous
// bytes, 16 per row / column, and the accumulator lane l holds pixel l % 16, channels (l / 16) * 8 .. + 7, which is
// 8 output bytes of the blocked layout.
//
// A wave makes MT 16-pixel tiles of one row x NT tiles of 16 output channels; the WAVES waves of a group take
// neighbouring pixel tiles of the same output channels (same weight tiles), KSPLIT waves split the K steps of a tile
// and sum in LDS.
//
// LINALG 2 (PortLinAlg.hlsli): 16x32x8 matrices. A K step is a channel block at the taps (dy, 0), (dy, 1) or at
// (dy, 2) and the pixel after it, whose weights are zero: 6 * CB steps, weight tiles of 512 bytes [oc / 16][dy * 2 +
// pair][ic / 16] (16 output channels x 32 bytes); a 16-pixel tile is two B matrices of 8 pixels.

#ifndef KS
#define KS 3
#endif
#ifndef MT
#define MT 2
#endif
#ifndef NT
#define NT 4
#endif
#ifndef WAVES
#define WAVES 4
#endif
#define CB (CIN / 16)
#define NB (COUT / 16)
#define TAPS (KS * KS)
#if LINALG == 2
#define KSTEPS (6 * CB)
#else
#define KSTEPS (TAPS * CB)
#endif
#ifndef KSPLIT
#define KSPLIT 1
#endif
#define KPART (KSTEPS / KSPLIT)
#ifndef BATCH
#define BATCH 1
#endif
#if KPART % BATCH
#error BATCH must divide the K steps of a part
#endif
#ifndef STRIDE
#define STRIDE 1
#endif
// Batches of a row of taps: the K loop goes over the input channel blocks then and divides no index, which the linear one
// does per load. Neither loop was timed on Windows, see ags_tap_rows in build.py for what was looked at. RDNA3's kernels
// keep the linear one
#define TAP_ROWS (!LINALG && BATCH == KS && KSPLIT == 1 && !RDNA3)

#if LINALG
#define RS "RootConstants(num32BitConstants=12, b0), UAV(u1), SRV(t1), SRV(t2), UAV(u0)"
#else
#define RS "RootConstants(num32BitConstants=12, b0), UAV(u1), SRV(t1), SRV(t2), UAV(u0), UAV(u0, space=2147420894)"
#endif

RWByteAddressBuffer In : register(u1);
ByteAddressBuffer Wt : register(t1);
ByteAddressBuffer Params : register(t2);
RWByteAddressBuffer Out : register(u0);
// Output size W x H in a buffer WP pixels wide; the input buffer is inH + 2 rows of inWP pixels (stride-S convs read
// input pixel S * x + tap); sums are clamped to [-clampV, clampV - 1] before requantizing
cbuffer Constants : register(b0) { uint W, H, WP, posScale, shifts, unitsX, inH, inWP, clampV, pad0, pad1, pad2; };

int Requant(int v, int negScale)
{
	v = clamp(v, -int(clampV), int(clampV) - 1);
	uint shiftPos = shifts & 31, shiftNeg = (shifts >> 8) & 31;
	int roundPos = int(1u << ((shifts + 31) & 31)), roundNeg = int(1u << (((shifts >> 8) + 31) & 31));
	int r = ((int(posScale) * max(v, 0) + roundPos) >> shiftPos) + ((min(v, 0) * negScale + roundNeg) >> shiftNeg);
	return clamp(r, -128, 127);
}

// Byte offset of pixel (bx, by) of the halo'd buffer, channel block cb
uint PixelOffset(uint cb, uint bx, uint by) { return ((cb * (H + 2) + by) * WP + bx) * 16; }
uint InOffset(uint cb, uint bx, uint by) { return ((cb * (inH + 2) + by) * inWP + bx) * 16; }

// 4 requantized output channels oc0 .. + 3 packed in a dword, from their sums
uint Pack4(int4 s, uint oc0)
{
	uint r = 0;
	[unroll] for (uint k = 0; k < 4; k++)
	{
		int2 p = asint(Params.Load2((oc0 + k) * 8));
		r |= (uint(Requant(s[k] + p.x, p.y)) & 0xFF) << (8 * k);
	}
	return r;
}


#if LINALG
#include "PortLinAlg.hlsli"
// B matrices of a unit: 16 / XSPLIT pixels each
#define XT (MT * XSPLIT)
#elif RDNA3
#include "AmdRdna3.hlsli"
#else
RWByteAddressBuffer AmdExtD3DShaderIntrinsicsUAV : register(u0, space2147420894);

uint AmdMagic(uint opcode, uint phase, uint data, uint arg0, uint arg1)
{
	uint code = (0x5u << 28) | ((data & 0xFFFF) << 8) | ((phase & 0x3) << 24) | (opcode & 0xFF);
	uint ret;
	AmdExtD3DShaderIntrinsicsUAV.InterlockedCompareExchange(code, arg0, arg1, ret);
	return ret;
}

uint MatrixIO(uint channel, uint reg, uint type) { return channel | (reg << 4) | (type << 8); }

// C += A * B, 16x16x16 int8 -> int32. Lane l: A row l % 16, K (l / 16) * 8 .. + 7; B column l % 16, same K; C column
// l % 16, rows (l / 16) * 8 + r in c[r]
void MatMulAccI8(uint2 a, uint2 b, inout uint c[8])
{
	const uint MulAcc = 0x28, RegA = 1, RegB = 2, RegC = 3, OpI32I8 = 0xC;
	AmdMagic(MulAcc, 0, MatrixIO(0, 0, RegA), a.x, a.y);
	AmdMagic(MulAcc, 0, MatrixIO(1, 0, RegA), 0, 0);
	AmdMagic(MulAcc, 0, MatrixIO(0, 1, RegA), 0, 0);
	AmdMagic(MulAcc, 0, MatrixIO(1, 1, RegA), 0, 0);
	AmdMagic(MulAcc, 0, MatrixIO(0, 0, RegB), b.x, b.y);
	AmdMagic(MulAcc, 0, MatrixIO(1, 0, RegB), 0, 0);
	AmdMagic(MulAcc, 0, MatrixIO(0, 1, RegB), 0, 0);
	AmdMagic(MulAcc, 0, MatrixIO(1, 1, RegB), 0, 0);
	AmdMagic(MulAcc, 0, MatrixIO(0, 0, RegC), c[0], c[1]);
	AmdMagic(MulAcc, 0, MatrixIO(1, 0, RegC), c[2], c[3]);
	AmdMagic(MulAcc, 0, MatrixIO(0, 1, RegC), c[4], c[5]);
	AmdMagic(MulAcc, 0, MatrixIO(1, 1, RegC), c[6], c[7]);
	AmdMagic(MulAcc, 1, OpI32I8, 0, 0);
	[unroll] for (uint r = 0; r < 8; r++)
		c[r] = AmdMagic(MulAcc, 2, MatrixIO(r % 4, r / 4, 0), 0, 0);
}
#endif

#if KSPLIT > 1 || LINALG
groupshared uint LDS[WAVES * MT * NT * 256];
#endif

#if TAP_ROWS
// Operand byte offsets of tap u_ of the loaded row: weight tile of oc tile n, activation tile of pixel tile m
// (the lane's own offset is in the bases: AMD's compiler adds a scalar and a constant per load then)
#define W_OFF(u_, n) (wBase[n] + wRow + (u_) * CB * 256)
#define A_OFF(u_, m) (xBase[m] + xRow + (u_) * 16)
#define STEP(s_, u_) (u_)
// Batch dst from tap row ty of input channel block cb
#define LOAD_ROW(dst, cb, ty) \
	wRow = ((ty) * KS * CB + (cb)) * 256, xRow = (cb) * xBlock + (ty) * xPitch; \
	LOAD(dst, 0)
#else
// Operand byte offsets of K step s_: weight tile of oc tile n, activation tile of pixel tile m (row-major 16 bytes
// per row / column either way)
#if LINALG == 2
#define W_OFF(s_, n) ((((ng * NT + (n)) * 6 + (s_) / CB) * CB + (s_) % CB) * 512)
// B matrix x of the unit: 32 bytes a pixel from its tap (dy, 0) or (dy, 2)
#define A_OFF(s_, x) InOffset((s_) % CB, STRIDE * (ux * MT * 16 + (x) * 8) + (((s_) / CB) % 2) * 2, \
	STRIDE * row + ((s_) / CB) / 2)
#else
#define W_OFF(s_, n) ((((ng * NT + (n)) * TAPS + (s_) / CB) * CB + (s_) % CB) * 256 + lo)
#define A_OFF(s_, m) (InOffset((s_) % CB, STRIDE * (ux * MT + (m)) * 16 + ((s_) / CB) % KS + 1 - KS / 2, \
	STRIDE * row + ((s_) / CB) / KS + 1 - KS / 2) + loX)
#endif

#define STEP(s_, u_) min((s_) + (u_), k1 - 1)
#endif
#if LINALG
#define LOAD(dst, s_) [unroll] for (uint u_ = 0; u_ < BATCH; u_++) { \
	[unroll] for (uint n_ = 0; n_ < NT; n_++) dst##W[u_][n_] = LA_LOAD_A(Wt, W_OFF(STEP(s_, u_), n_), KBYTES); \
	[unroll] for (uint m_ = 0; m_ < XT; m_++) dst##X[u_][m_] = LA_LOAD_B(In, A_OFF(STEP(s_, u_), m_), 16 * STRIDE); }
#define MMA(src) [unroll] for (uint u_ = 0; u_ < BATCH; u_++) [unroll] for (uint m_ = 0; m_ < XT; m_++) \
	[unroll] for (uint n_ = 0; n_ < NT; n_++) LA_MMA(c[m_][n_], src##W[u_][n_], src##X[u_][m_]);
#define DECL(name) MatA name##W[BATCH][NT]; MatB name##X[BATCH][XT];
#else
#if RDNA3
#define LOAD(dst, s_) 	[unroll] for (uint u_ = 0; u_ < BATCH; u_++) { 	[unroll] for (uint n_ = 0; n_ < NT; n_++) dst##W[u_][n_] = Wt.Load4(W_OFF(STEP(s_, u_), n_)); 	[unroll] for (uint m_ = 0; m_ < MT; m_++) dst##X[u_][m_] = In.Load4(A_OFF(STEP(s_, u_), m_)); }
#define DECL(name) uint4 name##W[BATCH][NT]; uint4 name##X[BATCH][MT];
#else
#define LOAD(dst, s_) 	[unroll] for (uint u_ = 0; u_ < BATCH; u_++) { 	[unroll] for (uint n_ = 0; n_ < NT; n_++) dst##W[u_][n_] = Wt.Load2(W_OFF(STEP(s_, u_), n_)); 	[unroll] for (uint m_ = 0; m_ < MT; m_++) dst##X[u_][m_] = In.Load2(A_OFF(STEP(s_, u_), m_)); }
#define DECL(name) uint2 name##W[BATCH][NT]; uint2 name##X[BATCH][MT];
#endif
#define MMA(src) 	[unroll] for (uint u_ = 0; u_ < BATCH; u_++) 	[unroll] for (uint m_ = 0; m_ < MT; m_++) [unroll] for (uint n_ = 0; n_ < NT; n_++) 		MatMulAccI8(src##W[u_][n_], src##X[u_][m_], c[m_][n_].v);
#if !RDNA3
struct Acc { uint v[8]; };
#endif
#endif

[RootSignature(RS)]
[numthreads(32 * WAVES, 1, 1)]
[WaveSize(32)]
void main(uint3 gid : SV_GroupID, uint tid : SV_GroupIndex)
{
	const uint wave = tid / 32, lane = tid % 32;
	// KSPLIT waves share a work unit, each summing KSTEPS / KSPLIT of its K steps
	const uint part = wave % KSPLIT, slot = wave / KSPLIT;
	const uint ng = gid.y;
	const uint unitAll = gid.x * (WAVES / KSPLIT) + slot;
	const uint unit = min(unitAll, unitsX * H - 1);
	const uint ux = unit % unitsX, row = unit / unitsX;
#if LINALG
	const uint lo = 0, loX = 0;
#elif RDNA3
	const uint lo = (lane % 16) * 16, loX = (lane % 16) * 16 * STRIDE;
#else
	const uint lo = (lane % 16) * 16 + (lane / 16) * 8, loX = (lane % 16) * 16 * STRIDE + (lane / 16) * 8;
#endif

#if LINALG
	MatC c[XT][NT];
	[unroll] for (uint m = 0; m < XT; m++) [unroll] for (uint n = 0; n < NT; n++) c[m][n] = LA_ZERO();
#else
	Acc c[MT][NT];
	[unroll] for (uint m = 0; m < MT; m++) [unroll] for (uint n = 0; n < NT; n++) [unroll] for (uint r = 0; r < 8; r++)
		c[m][n].v[r] = 0;
#endif

	// Batches of BATCH steps, double buffered: the next batch's loads go out before this one's multiplies
	DECL(b0) DECL(b1)
#if TAP_ROWS
	const uint xPitch = inWP * 16, xBlock = (inH + 2) * xPitch;
	uint wBase[NT], xBase[MT], wRow, xRow;
	[unroll] for (uint bn = 0; bn < NT; bn++)
		wBase[bn] = (ng * NT + bn) * KSTEPS * 256 + lo;
	[unroll] for (uint bm = 0; bm < MT; bm++)
		xBase[bm] = InOffset(0, STRIDE * (ux * MT + bm) * 16 + 1 - KS / 2, STRIDE * row + 1 - KS / 2) + loX;
	LOAD_ROW(b0, 0, 0)
	// Always CB, inWP is 34 or more (EnsureTensor in NetworkPort.cpp). AMD's D3D12 compiler unrolls a loop whose trip count
	// it sees and moves the loads down to their multiplies: load, wait, multiply. It keeps this one, and the next row's
	// loads in front of the multiplies
	const uint blocks = min(CB, inWP);
	[loop] for (uint cb = 0; cb < blocks; cb++)
	{
		LOAD_ROW(b1, cb, 1)
		MMA(b0)
		LOAD_ROW(b0, cb, 2)
		MMA(b1)
		if (cb == blocks - 1)
			break;
		LOAD_ROW(b1, cb + 1, 0)
		MMA(b0)
		b0W = b1W, b0X = b1X;
	}
	MMA(b0)
#else
	const uint k0 = part * KPART, k1 = k0 + KPART;
	LOAD(b0, k0)
	uint s = k0;
	[loop] for (; s + 2 * BATCH <= k1; s += 2 * BATCH)
	{
		LOAD(b1, s + BATCH)
		MMA(b0)
		LOAD(b0, s + 2 * BATCH)
		MMA(b1)
	}
	if ((KPART / BATCH) % 2)
	{
		MMA(b0)
	}
#endif

#if KSPLIT > 1 || LINALG
	// All tiles to LDS, column major (word pixel * 16 + channel), then each wave of the unit finishes some of them
#if LINALG
	[unroll] for (uint m = 0; m < XT; m++)
		[unroll] for (uint n = 0; n < NT; n++)
			LA_STORE(c[m][n], LDS, (wave * MT * NT + (m / XSPLIT) * NT + n) * 256 + (m % XSPLIT) * 128);
#else
	[unroll] for (uint m = 0; m < MT; m++)
		[unroll] for (uint n = 0; n < NT; n++)
		{
			const uint base = (wave * MT * NT + m * NT + n) * 256;
			[unroll] for (uint r = 0; r < 8; r++)
#if RDNA3
				LDS[base + (lane % 16) * 16 + TileChannel(r)] = c[m][n].v[r];
#else
				LDS[base + (lane % 16) * 16 + (lane / 16) * 8 + r] = c[m][n].v[r];
#endif
		}
#endif
	GroupMemoryBarrierWithGroupSync();
#endif

	// Epilogue: pixel l % 16, output channels (l / 16) * 8 .. + 7 of each tile
	[unroll] for (uint t = 0; t < (MT * NT + KSPLIT - 1) / KSPLIT; t++)
	{
		const uint tile = t * KSPLIT + part;
		const uint m = min(tile / NT, MT - 1), n = tile % NT;
		int s8[8];
#if KSPLIT > 1 || LINALG
		[unroll] for (uint r = 0; r < 8; r++)
		{
			s8[r] = 0;
			[unroll] for (uint p = 0; p < KSPLIT; p++)
				s8[r] += int(LDS[((slot * KSPLIT + p) * MT * NT + m * NT + n) * 256 + (lane % 16) * 16 + (lane / 16) * 8 + r]);
		}
#elif RDNA3
		Channels8(c[m][n].v, s8);
#else
		[unroll] for (uint r = 0; r < 8; r++)
			s8[r] = int(c[m][n].v[r]);
#endif
		const uint x = (ux * MT + m) * 16 + lane % 16;
		const uint oc0 = (ng * NT + n) * 16 + (lane / 16) * 8;
		const uint2 o = uint2(Pack4(int4(s8[0], s8[1], s8[2], s8[3]), oc0), Pack4(int4(s8[4], s8[5], s8[6], s8[7]), oc0 + 4));
		// Every lane stores, the ones outside the image to the scratch bytes after the tensor: a divergent branch
		// here lets the compiler sink some of the intrinsics' result reads into it, which then run with some lanes
		// off and return wrong sums
		const bool inside = unitAll < unitsX * H && x < W && tile < MT * NT;
		Out.Store2(inside ? PixelOffset(ng * NT + n, x + 1, row + 1) + (lane / 16) * 8 : NB * (H + 2) * WP * 16 + lane * 8, o);
	}
}
