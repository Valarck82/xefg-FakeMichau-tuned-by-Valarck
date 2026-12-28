// The U-Net's two ends on the CUDA path (PortCuda.cu): XeFG's input and output textures (R32G32B32A32_UINT, 16
// channels) are reached through XeFG's own descriptors, which a CUDA kernel can't take, so the convs read and write
// buffers and these copy.
//
// KIND 0: XeFG's input texture -> the first conv's input, a pixel-major tensor ((y + 1) * WP + x + 1) * 16 with the
//   channels in order: every dword + 0x80808080 as XeFG's 47728 reads it, and a halo of the texels around the image as
//   that shader would read them (0 outside the texture, so -128 after the add): one pixel left and top, two right,
//   three below, which is as far as the pooling conv's positions reach.
// KIND 1: the last conv's output, the same kind of tensor with channel c stored at byte 2 * (c % 8) + c / 8
//   (PortCudaLayout.h StoragePos), -> XeFG's output texture.

#ifndef KIND
#define KIND 0
#endif

// W x H: the image; WP: the tensor's pixels per row
cbuffer Constants : register(b0) { uint W, H, WP, pad0; };

#if HALF_RES
uint2 FullSize() { return uint2(pad0 & 65535u, pad0 >> 16); }

float4 Bytes(uint v) { return (v >> uint4(0, 8, 16, 24)) & 255u; }

// Filter each channel separately, before the input bias or output permutation.
uint4 Filter4(uint4 a, uint4 b, uint4 c, uint4 d, float2 t)
{
	uint4 result;
	[unroll] for (uint i = 0; i < 4; ++i)
	{
		float4 top = lerp(Bytes(a[i]), Bytes(b[i]), t.x);
		float4 bottom = lerp(Bytes(c[i]), Bytes(d[i]), t.x);
		uint4 v = uint4(round(lerp(top, bottom, t.y)));
		result[i] = v.x | (v.y << 8) | (v.z << 16) | (v.w << 24);
	}
	return result;
}
#endif

#if KIND == 0

#define RS "RootConstants(num32BitConstants=4, b0), DescriptorTable(SRV(t0)), UAV(u0)"
Texture2D<uint4> InTex : register(t0);
RWByteAddressBuffer Out : register(u0);

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	if (id.x >= W + 3 || id.y >= H + 4)
		return;
#if HALF_RES
	uint4 value = 0;
	if (all(id.xy >= 1) && all(id.xy <= uint2(W, H)))
	{
		// A 2x2 box for exact halves. Keep centers aligned for rounded sizes.
		float2 p = (float2(id.xy) - 0.5) * FullSize() / float2(W, H) - 0.5;
		int2 a = int2(floor(p)), b = min(a + 1, int2(FullSize()) - 1);
		value = Filter4(InTex.Load(int3(a, 0)), InTex.Load(int3(b.x, a.y, 0)),
			InTex.Load(int3(a.x, b.y, 0)), InTex.Load(int3(b, 0)), frac(p));
	}
	Out.Store4((id.y * WP + id.x) * 16, value + 0x80808080u);
#else
	Out.Store4((id.y * WP + id.x) * 16, InTex.Load(int3(int2(id.xy) - 1, 0)) + 0x80808080u);
#endif
}

#else

#define RS "RootConstants(num32BitConstants=4, b0), UAV(u1), DescriptorTable(UAV(u0))"
RWByteAddressBuffer In : register(u1);
RWTexture2D<uint4> OutTex : register(u0);

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
#if HALF_RES
	if (any(id.xy >= FullSize()))
		return;
	float2 p = max(0.0, (float2(id.xy) + 0.5) * float2(W, H) / FullSize() - 0.5);
	uint2 a = uint2(p) + 1, b = min(a + 1, uint2(W, H));
	uint4 stored = Filter4(In.Load4((a.y * WP + a.x) * 16), In.Load4((a.y * WP + b.x) * 16),
		In.Load4((b.y * WP + a.x) * 16), In.Load4((b.y * WP + b.x) * 16), frac(p));
#else
	if (id.x >= W || id.y >= H)
		return;
	const uint4 stored = In.Load4(((id.y + 1) * WP + id.x + 1) * 16);
#endif
	uint4 texel = 0;
	[unroll] for (uint c = 0; c < 16; c++)
	{
		const uint at = 2 * (c % 8) + c / 8;
		texel[c / 4] |= ((stored[at / 4] >> (8 * (at % 4))) & 0xFF) << (8 * (c % 4));
	}
	OutTex[id.xy] = texel;
}

#endif
