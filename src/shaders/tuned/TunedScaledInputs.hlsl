// valarck: depth and motion vectors an upscaler hands over (already at its render size) taken down to outSize, 80 % of
// that per axis (FrameGenerator::CaptureHalf). The same choice as upstream's HalfInputs.hlsl, for blocks that aren't
// 2 x 2: each output texel takes one pixel of its footprint in the source (first or last texel per axis), with its
// motion vector, never a mix of two. A footprint with an edge in it gives its farthest pixel where a footprint around
// it is all in front (XeFG widens what is in front by itself), else its nearest, so that what is only a pixel or two
// wide stays. Compiled to DXIL with the Windows SDK's dxc by the workflow (shaders/TunedScaledInputs.h).

#define RS "RootConstants(num32BitConstants=9, b0), DescriptorTable(SRV(t0, numDescriptors=2), UAV(u0, numDescriptors=2))"

cbuffer Constants : register(b0)
{
	uint2 depthBase;  // top left of the valid region in each source
	uint2 vectorBase;
	uint2 size;       // of that region, the same in both
	uint2 outSize;    // of the output, at most size and more than half of it per axis
	uint inverted;    // depth 1 is near
};

Texture2D<float> depths : register(t0);
Texture2D<float2> vectors : register(t1);
RWTexture2D<float> outDepths : register(u0);
RWTexture2D<float2> outVectors : register(u1);

// Split each axis once. For source size S, output D = round(4*S/5), S >= 5 gives 0 < 2*(S-D) <= D.
// Write i*S = q*D + r. Adding one source pixel footprint advances q by 1, plus a carry if r + S-D >= D.
// The last pixel is inclusive, so the carry there is strictly >. Keep both endpoints even at odd sizes.
struct Footprint
{
	uint2 lo, hi, prevLo, prevHi, nextLo, nextHi;
};

Footprint Bounds(uint2 id)
{
	const uint2 t = id * size, q = t / outSize, r = t - q * outSize, e = size - outSize;
	Footprint p;
	p.lo = q;
	p.hi = q + 1 + uint2(r + e > outSize);
	p.prevLo = q - 1 - uint2(r < e);
	p.prevHi = q - uint2(r == 0);
	p.nextLo = q + 1 + uint2(r + e >= outSize);
	p.nextHi = q + 2 + uint2(r + 2 * e > outSize);
	return p;
}

// The caller rejects out-of-bounds neighbours before using their coordinates.
uint2 Pixel(Footprint f, int2 delta, uint k)
{
	const uint2 x = delta.x < 0 ? uint2(f.prevLo.x, f.prevHi.x) :
		delta.x > 0 ? uint2(f.nextLo.x, f.nextHi.x) : uint2(f.lo.x, f.hi.x);
	const uint2 y = delta.y < 0 ? uint2(f.prevLo.y, f.prevHi.y) :
		delta.y > 0 ? uint2(f.nextLo.y, f.nextHi.y) : uint2(f.lo.y, f.hi.y);
	return uint2((k & 1) ? x.y : x.x, (k >> 1) ? y.y : y.x);
}

// Depth with smaller values nearer, whichever way the buffer goes
float Distance(uint2 pixel)
{
	const float depth = depths.Load(int3(pixel + depthBase, 0));
	return inverted ? -depth : depth;
}

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= outSize))
		return;

	const Footprint fp = Bounds(id.xy);
	uint2 nearest = Pixel(fp, int2(0, 0), 0), farthest = nearest;
	float near = Distance(nearest), far = near;

	for (uint k = 1; k < 4; k++)
	{
		const uint2 p = Pixel(fp, int2(0, 0), k);
		const float d = Distance(p);

		if (d < near)
		{
			near = d;
			nearest = p;
		}

		if (d >= far)
		{
			far = d;
			farthest = p;
		}
	}

	uint2 pick = nearest;

	if (near != far)
	{
		const float middle = (near + far) * 0.5;

		for (uint n = 0; n < 9 && all(pick == nearest); n++)
		{
			const int2 delta = int2(n % 3, n / 3) - 1;
			const int2 block = int2(id.xy) + delta;

			if (n == 4 || block.x < 0 || block.y < 0 || uint(block.x) >= outSize.x || uint(block.y) >= outSize.y)
				continue;

			float blockFar = Distance(Pixel(fp, delta, 0));

			for (uint j = 1; j < 4; j++)
				blockFar = max(blockFar, Distance(Pixel(fp, delta, j)));

			if (blockFar < middle)
				pick = farthest;
		}
	}

	outDepths[id.xy] = depths.Load(int3(pick + depthBase, 0));
	outVectors[id.xy] = vectors.Load(int3(pick + vectorBase, 0));
}
