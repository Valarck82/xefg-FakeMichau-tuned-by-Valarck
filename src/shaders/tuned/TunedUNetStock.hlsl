// The fusion U-Net at half its resolution on XeFG's own shaders (the Stock variant), what runs around them. XeFG's layers read
// texels by their position and find 0 outside the texture, so they take any size: the network runs one size down in XeFG's own
// textures, each layer's output where a later one has its size (NetworkPort.cpp's RecordStockUNet). PASS:
//   0: XeFG's input texture (W x H, 16 channels, bytes 0 .. 127) -> the first layer's input and the last one's skip, dstW x dstH.
//      Each pixel is the area average of the texels it covers, as in TunedUNetDown.hlsl;
//   1: zeros in the two pixels to the right of and below the dstW x dstH that a layer wrote in a larger texture, in as many of its
//      slices (the groups along y), which is what the next layer has to find outside;
//   2: the last layer's output (dstW x dstH) -> XeFG's output texture (W x H), bilinear, edges clamped, as in
//      TunedUNetUpscale.hlsl.
// The root signature is XeFG's layers' too, with a table for each of the views that go to other textures here. Dispatch: 0 and
// 2 in groups of 8 x 8 pixels of what they write, 1 in groups of 64 pixels x a slice. Compiled to DXIL by the workflow
// (build_unet_scale_dxil.py); D3D12OnVk translates it, as it does XeFG's.

#define RS "RootConstants(num32BitConstants=12, b0), DescriptorTable(SRV(t0)), DescriptorTable(SRV(t4)), " \
	"DescriptorTable(UAV(u0)), DescriptorTable(SRV(t1), SRV(t2), SRV(t3))"

cbuffer Constants : register(b0) { uint W, H, dstW, dstH; };

Texture2DArray<uint4> Src : register(t0);
RWTexture2DArray<uint4> Dst : register(u0);

// GLSL's unpackUnorm4x8 and packUnorm4x8
float4 Unpack(uint v)
{
	return float4(v & 0xffu, (v >> 8) & 0xffu, (v >> 16) & 0xffu, v >> 24) / 255.0;
}

uint Pack(float4 c)
{
	const uint4 b = uint4(round(saturate(c) * 255.0));
	return b.x | (b.y << 8) | (b.z << 16) | (b.w << 24);
}

#if PASS == 0
void Down(uint2 p)
{
	if (p.x >= dstW || p.y >= dstH)
		return;

	// The texels under [a, b), at most 3 per axis (scale up to 2). One outside weighs exactly 0 and adds exactly 0
	const float2 scale = float2(W, H) / float2(dstW, dstH);
	const float2 a = float2(p) * scale, b = a + scale;
	const int2 first = int2(floor(a)), last = int2(W, H) - 1;
	uint4 t[3][3];
	[unroll] for (int ly = 0; ly < 3; ly++)
		[unroll] for (int lx = 0; lx < 3; lx++)
			t[ly][lx] = Src.Load(int4(clamp(first + int2(lx, ly), int2(0, 0), last), 0, 0));

	float4 sum[4] = { float4(0.0, 0.0, 0.0, 0.0), float4(0.0, 0.0, 0.0, 0.0), float4(0.0, 0.0, 0.0, 0.0),
		float4(0.0, 0.0, 0.0, 0.0) };
	float total = 0.0;
	[unroll] for (int dy = 0; dy < 3; dy++)
	{
		const float wy = max(0.0, min(b.y, float(first.y + dy + 1)) - max(a.y, float(first.y + dy)));
		[unroll] for (int dx = 0; dx < 3; dx++)
		{
			const float w = wy * max(0.0, min(b.x, float(first.x + dx + 1)) - max(a.x, float(first.x + dx)));
			[unroll] for (uint k = 0; k < 4; k++)
				sum[k] += w * Unpack(t[dy][dx][k]);
			total += w;
		}
	}

	uint4 o;
	[unroll] for (uint k = 0; k < 4; k++)
		o[k] = Pack(sum[k] / total);
	Dst[uint3(p, 0)] = o;
}
#elif PASS == 2
void Upscale(uint2 p)
{
	if (p.x >= W || p.y >= H)
		return;
	const float2 f = (float2(p) + 0.5) * float2(dstW, dstH) / float2(W, H) - 0.5;
	const float2 fl = floor(f), t = f - fl;
	const int2 last = int2(dstW, dstH) - 1;
	const int2 p0 = clamp(int2(fl), int2(0, 0), last), p1 = clamp(int2(fl) + 1, int2(0, 0), last);
	const uint4 s00 = Src.Load(int4(p0, 0, 0)), s10 = Src.Load(int4(p1.x, p0.y, 0, 0)), s01 = Src.Load(int4(p0.x, p1.y, 0, 0)),
		s11 = Src.Load(int4(p1, 0, 0));
	const float4 w = float4((1.0 - t.x) * (1.0 - t.y), t.x * (1.0 - t.y), (1.0 - t.x) * t.y, t.x * t.y);
	uint4 o;
	[unroll] for (uint k = 0; k < 4; k++)
		o[k] = Pack(w.x * Unpack(s00[k]) + w.y * Unpack(s10[k]) + w.z * Unpack(s01[k]) + w.w * Unpack(s11[k]));
	Dst[uint3(p, 0)] = o;
}
#endif

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
#if PASS == 1
	// The columns, then the rows under them and the corner
	const uint n = group.x * 64u + index, columns = 2u * dstH;
	if (n < columns)
		Dst[uint3(dstW + (n & 1u), n >> 1u, group.y)] = uint4(0u, 0u, 0u, 0u);
	else if (n - columns < 2u * (dstW + 2u))
		Dst[uint3((n - columns) >> 1u, dstH + (n & 1u), group.y)] = uint4(0u, 0u, 0u, 0u);
#else
	const uint2 p = group.xy * 8u + uint2(index & 7u, index >> 3u);
#if PASS == 0
	Down(p);
#else
	Upscale(p);
#endif
#endif
}
