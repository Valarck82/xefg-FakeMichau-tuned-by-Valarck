// XeFG's stem, the pass between its flows and its fusion network: for every generated pixel the two real frames warped
// along the optical flow and along the game's motion vectors, which the blend mixes later, and from those and the
// unwarped frames the network's input, a 1x1 convolution over the 4 x 20 values of a 2x2 quad.
//
// Same inputs, bindings and constants as XeFG's shader and the same output bits, for about two thirds of its time. It's
// the biggest pass of a generated frame, and XeFG's does a lot of it four times per quad or for nothing:
// - the four pixels of a quad mostly lie between the same texels of the flow: 4 to 9 loads instead of 16;
// - with motion vectors of half the output's size they are in the same cell of the splat, which is picked once;
// - the game's depth only counts in holes of the splat, the dither only next to the frame's border.
//
// LOW 1: motion vectors and depth smaller than the output (XeFG's 41888 and 42068 bytes), 0: of its size (38704, 38888)
// TEN 1: 10-bit outputs, whose fourth warp has a texture of its own (42068, 38888)
// INVERTED 1: depth 1 is near (LOW only, the other doesn't read depth)

#ifndef LOW
#define LOW 0
#endif
#ifndef TEN
#define TEN 0
#endif
#ifndef INVERTED
#define INVERTED 0
#endif

cbuffer Constants : register(b6)
{
	uint2 previousBase, previousSize; // the two real frames in their textures
	uint2 nextBase, nextSize;
	uint2 size; // of the output
	float2 texel;
	int2 vectorSize;
	uint2 pad0;
	int2 splatSize;
	float2 vectorRatio; // the output's pixels to the motion vectors'
	float2 vectorScale, cellOffset;
	float2 pad1, toOutput; // the splat's vectors to output pixels
	uint2 clearFrom, clearTo; // half size pixels of the network's padding
	int2 vectorBase, depthBase;
	uint2 flowSize, flowOutput;
	float2 pad2, previousTexel;
	float2 nextTexel;
	uint flowWidth;
	float flowScale;
	uint pq; // the colors are HDR10's
	uint sameSize;
	float time;
};
cbuffer Weights : register(b2) { uint4 weights[80]; };
cbuffer Scales : register(b3) { float4 scales[4]; };
cbuffer Biases : register(b4) { float4 biases[4]; };

SamplerState linearClamp : register(s0);
ByteAddressBuffer flows : register(t0); // to the previous frame and to the next, half floats
ByteAddressBuffer splat : register(t8); // the vector that lands on a cell, x of all cells and then y, 0: none
Texture2D<float4> previous : register(t2);
Texture2D<float4> next : register(t3);
Texture2D<float2> vectors : register(t4);
Texture2D<float> depths : register(t5);
Texture2D<float> dither : register(t6);
RWTexture2DArray<uint4> features : register(u0);
RWTexture2D<float4> warped0 : register(u1); // previous along the flow
RWTexture2D<float4> warped1 : register(u2); // next along the flow
RWTexture2D<float4> warped2 : register(u3); // previous along the vectors
#if TEN
RWTexture2D<float4> warped3 : register(u4); // next along the vectors, else in the others' alphas
#endif

static const float Inside = 0.500100017; // of the frame's border, for a bilinear sample

float4 Flow(uint x, uint y)
{
	const uint2 v = flows.Load2((flowWidth * y + x) << 3);
	return float4(f16tof32(v.x), f16tof32(v.x >> 16), f16tof32(v.y), f16tof32(v.y >> 16));
}

// A cell of the splat, its bits
struct Landed
{
	uint x, y;
	int2 texel; // of the motion vectors, for a hole
};

Landed Cell(int2 cell, int2 texelOf)
{
	const uint at = splatSize.x * cell.y + cell.x;
	Landed landed;
	landed.x = splat.Load(at << 2);
	landed.y = splat.Load((at + splatSize.y * splatSize.x) << 2);
	landed.texel = texelOf;
	return landed;
}

#if LOW
float NearOf(uint bits) { return 1.0 - float((bits >> 16) & 32767) * (1.0 / 32767.0); }
float Hole(int2 at)
{
	const float depth = depths.Load(int3(at, 0));
	return INVERTED ? -1000.0 - depth : depth + -1000.0;
}

// The cell itself or the one of its diagonal neighbours that is nearer to the camera, holes by the game's depth
Landed Pick(int2 cell)
{
	const int2 last = splatSize - 1, mid = clamp(cell, 0, last);
	const int2 low = clamp(cell - 1, 0, last), high = clamp(cell + 1, 0, last);
	const uint center = splat.Load((splatSize.x * mid.y + mid.x) << 2);
	const uint4 around = uint4(
		splat.Load((splatSize.x * low.y + low.x) << 2), splat.Load((splatSize.x * low.y + high.x) << 2),
		splat.Load((splatSize.x * high.y + low.x) << 2), splat.Load((splatSize.x * high.y + high.x) << 2));
	float here = NearOf(center);
	float4 there = float4(NearOf(around.x), NearOf(around.y), NearOf(around.z), NearOf(around.w));

	[branch] if (center == 0 || any(around == 0))
	{
		const int2 from = depthBase, to = depthBase + vectorSize - 1;
		const int2 lower = clamp(cell + depthBase - 1, from, to), upper = clamp(cell + depthBase + 1, from, to);
		if (center == 0)
			here = Hole(cell + depthBase);
		if (around.x == 0)
			there.x = Hole(lower);
		if (around.y == 0)
			there.y = Hole(int2(upper.x, lower.y));
		if (around.z == 0)
			there.z = Hole(int2(lower.x, upper.y));
		if (around.w == 0)
			there.w = Hole(upper);
	}

	const float top = max(-there.x, -there.y), bottom = max(-there.z, -there.w);
	int2 to = top > bottom ? int2(there.x < there.y ? -1 : 1, -1) : int2(there.z < there.w ? -1 : 1, 1);
	if (!(max(top, bottom) > -here))
		to = 0;

	const int2 picked = clamp(cell + to, 0, vectorSize - 1);
	return Cell(picked, picked);
}
#endif

// The motion to the next frame at a pixel, valid: from the splat
float2 Motion(Landed landed, float2 center, uint2 pixel, out bool valid)
{
	float2 motion = float2(f16tof32(landed.x), landed.y == 0 ? 0.0 : f16tof32(landed.y));
	valid = landed.x != 0;

	if (valid)
	{
		// Towards the frame's border from the splat to the pixel's own vector, dithered
		const float2 landing = abs((texel * 2.0) * (center - toOutput * motion) - 1.0);
		const float border = max(landing.x, landing.y);

		[branch] if (border > 0.899)
		{
			const float2 here = abs((center * 2.0) * texel - 1.0);
			const float fade = saturate((max(here.x, here.y) + -0.800000012) * 5.000000477 + 0.25) * 0.099000037;
			valid = !(1.0 - saturate(((-0.899999976 - fade) + border) / (0.100000024 - fade)) <
				dither.Load(int3(pixel & 31, 0)));
		}
	}

	[branch] if (!valid)
		motion = vectorScale * vectors.Load(int3(clamp(uint2(vectorBase + landed.texel), uint2(vectorBase),
			uint2(vectorBase + vectorSize - 1)), 0));

	return motion;
}

float3 Sample(Texture2D<float4> frame, float2 position, float2 low, float2 high, float2 frameTexel)
{
	return frame.SampleLevel(linearClamp, clamp(position, low, high) * frameTexel, 0).rgb;
}

// HDR10's curve to gamma 2.2, 1 at 350 nits
float3 FromPq(float3 v)
{
	const float3 e = exp2(log2(v) * 0.012683313);
	return min(exp2(log2(max(e + -0.8359375, 0.0) / (18.8515625 - e * 18.6875)) * 2.85336113) * 4.58973074, 1.0);
}

uint3 Quantize(float3 v) { return uint3(saturate(v) * 255.0); }

[numthreads(8, 16, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	if ((id.x >= clearFrom.x && id.x < clearTo.x) || (id.y >= clearFrom.y && id.y < clearTo.y))
	{
		features[uint3(id.xy, 0)] = 0;
		return;
	}

	if (any(id.xy >= clearTo))
		return;

	const uint2 corner = id.xy << 1;

	// The flow's texels around the quad, the third column and row for quads across two of its cells
	const float2 ratio = float2(flowSize - 1) / float2(flowOutput - 1);
	const float2 at0 = ratio * float2(corner), at1 = ratio * float2(corner | 1);
	const uint2 cell0 = uint2(floor(at0));
	const bool2 crosses = uint2(floor(at1)) != cell0;
	const uint3 xs = min(cell0.x + uint3(0, 1, 2), flowSize.x - 1), ys = min(cell0.y + uint3(0, 1, 2), flowSize.y - 1);
	float4 flow[3][3];
	flow[0][0] = Flow(xs.x, ys.x);
	flow[0][1] = Flow(xs.y, ys.x);
	flow[1][0] = Flow(xs.x, ys.y);
	flow[1][1] = Flow(xs.y, ys.y);
	flow[0][2] = flow[1][2] = flow[2][0] = flow[2][1] = flow[2][2] = 0;

	[branch] if (crosses.x)
	{
		flow[0][2] = Flow(xs.z, ys.x);
		flow[1][2] = Flow(xs.z, ys.y);
	}

	[branch] if (crosses.y)
	{
		flow[2][0] = Flow(xs.x, ys.z);
		flow[2][1] = Flow(xs.y, ys.z);
	}

	[branch] if (all(crosses))
		flow[2][2] = Flow(xs.z, ys.z);

	const float2 base0 = float2(previousBase), base1 = float2(nextBase);
	const float2 low0 = base0 + Inside, high0 = float2(previousSize + previousBase) - Inside;
	const float2 low1 = base1 + Inside, high1 = float2(nextSize + nextBase) - Inside;
	const float back = time / (1.0 - time);

	// The network's input: value k of the quad's pixels, a byte each
	uint inputs[20];
	uint k, r;

	[unroll] for (k = 0; k < 20; k++)
		inputs[k] = 0;

	Landed landed;
#if LOW
	int2 landedCell = 0;
#endif

	[unroll] for (uint i = 0; i < 4; i++)
	{
		const uint2 p = corner | uint2(i & 1, i >> 1);
		const float2 center = float2(p) + 0.5;

#if LOW
		const int2 cell = int2(floor((texel * center) * float2(vectorSize) + cellOffset) + 0.5);

		// The cell of the pixel before, as a rule
		if (i == 0)
			landed = Pick(cell);
		else [branch] if (any(cell != landedCell))
			landed = Pick(cell);

		landedCell = cell;
#else
		landed = Cell(p, sameSize ? int2(p) : int2(round(float2(vectorSize * p) * vectorRatio)));
#endif
		bool valid;
		const float2 motion = Motion(landed, center, p, valid);

		const float2 w = frac(float2(i & 1 ? at1.x : at0.x, i & 2 ? at1.y : at0.y)), n = 1.0 - w;
		const bool right = (i & 1) && crosses.x, down = (i & 2) && crosses.y;
		const float4 f00 = down ? (right ? flow[1][1] : flow[1][0]) : (right ? flow[0][1] : flow[0][0]);
		const float4 f10 = down ? (right ? flow[1][2] : flow[1][1]) : (right ? flow[0][2] : flow[0][1]);
		const float4 f01 = down ? (right ? flow[2][1] : flow[2][0]) : (right ? flow[1][1] : flow[1][0]);
		const float4 f11 = down ? (right ? flow[2][2] : flow[2][1]) : (right ? flow[1][2] : flow[1][1]);
		// In the order XeFG adds and multiplies, here and below: the samples' positions keep their last bit
		precise const float4 along = mad(f11, w.y * w.x, mad(f01, n.x * w.y, mad(f10, n.y * w.x, f00 * (n.y * n.x))));

		float3 flow0 = saturate(Sample(previous, (flowScale * along.xy + center) + base0, low0, high0, previousTexel));
		float3 flow1 = saturate(Sample(next, (flowScale * along.zw + center) + base1, low1, high1, nextTexel));
		float3 moved0 = 0, moved1 = 0;

		[branch] if (all(p < size))
		{
			precise const float2 way = back * motion;
			precise const float2 offset = way * toOutput;
			moved0 = Sample(previous, (center + base0) + offset, low0, high0, previousTexel);
			moved1 = Sample(next, (center + base1) - toOutput * motion, low1, high1, nextTexel);
		}

		float3 still0 = previous.Load(int3(previousBase + p, 0)).rgb, still1 = next.Load(int3(nextBase + p, 0)).rgb;

#if TEN
		warped0[p] = float4(flow0, 0);
		warped1[p] = float4(flow1, 0);
		warped2[p] = float4(moved0, 0);
		warped3[p] = float4(moved1, 0);
#else
		warped0[p] = float4(flow0, moved1.r);
		warped1[p] = float4(flow1, moved1.g);
		warped2[p] = float4(moved0, moved1.b);
#endif

		[branch] if (pq == 1)
		{
			moved0 = FromPq(moved0);
			moved1 = FromPq(moved1);
			flow0 = FromPq(flow0);
			flow1 = FromPq(flow1);
			still0 = FromPq(still0);
			still1 = FromPq(still1);
		}

		const uint3 bytes[6] = { Quantize(moved0), Quantize(moved1), Quantize(flow0), Quantize(flow1), Quantize(still0),
			Quantize(still1) };
		const uint shift = 8 * i;

		[unroll] for (k = 0; k < 6; k++)
			[unroll] for (r = 0; r < 3; r++)
				inputs[3 * k + r + (k > 3)] |= bytes[k][r] << shift;

		inputs[12] |= (valid ? 255u : 0u) << shift;
	}

	int4 sums[4];

	[unroll] for (r = 0; r < 4; r++)
		sums[r] = 0;

	[unroll] for (k = 0; k < 20; k++)
	{
		const uint bytes = inputs[k] ^ 0x80808080u;

		[unroll] for (r = 0; r < 4; r++)
		{
			const uint4 w = weights[4 * k + r];
			sums[r] = int4(dot4add_i8packed(bytes, w.x, sums[r].x), dot4add_i8packed(bytes, w.y, sums[r].y),
				dot4add_i8packed(bytes, w.z, sums[r].z), dot4add_i8packed(bytes, w.w, sums[r].w));
		}
	}

	uint4 output;

	[unroll] for (r = 0; r < 4; r++)
	{
		const uint4 v = uint4(clamp(int4(scales[r] * float4(sums[r]) + biases[r]), 0, 127));
		output[r] = v.x | v.y << 8 | v.z << 16 | v.w << 24;
	}

	features[uint3(id.xy, 0)] = output;
}
