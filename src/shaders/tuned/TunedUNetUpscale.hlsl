// valarck: TunedUNetUpscale.comp for the network port's D3D12 path (its DXIL kernels: Windows, or vkd3d-proton with
// "Run on vkd3d-proton's Vulkan device" off). The fusion U-Net at a reduced resolution, its output: the last
// layer's tensor (srcW x srcH, one 16-channel block of bytes 0 .. 127, rows of srcWP pixels, a pixel at
// (y + 1) * srcWP + x + 1, 16 bytes each) -> XeFG's output texture (W x H), bilinear, edges clamped, as in
// TunedUNetUpscale.comp. Root signature of a U-Net conv writing XeFG's texture (root parameter N is binding N of the
// SPIR-V kernel, 2 .. 5 unused). Dispatch: (ceil(W / 8), ceil(H / 8), 1), a group of 64 covering an 8 x 8 tile.
// Compiled to DXIL by build_unet_scale_dxil.py.

#define RS "RootConstants(num32BitConstants=12, b0), UAV(u1), SRV(t1), SRV(t2), SRV(t3), UAV(u0), DescriptorTable(UAV(u3))"

cbuffer Constants : register(b0) { uint W, H, srcW, srcH, srcWP, srcHB; };

RWByteAddressBuffer Src : register(u1);
RWTexture2D<uint4> Dst : register(u3); // XeFG's own UAV

uint4 At(int2 p)
{
	return Src.Load4((uint(p.y + 1) * srcWP + uint(p.x + 1)) * 16);
}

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

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint index : SV_GroupIndex)
{
	const uint2 p = group.xy * 8u + uint2(index & 7u, index >> 3u);
	if (p.x >= W || p.y >= H)
		return;
	const float2 f = (float2(p) + 0.5) * float2(srcW, srcH) / float2(W, H) - 0.5;
	const float2 fl = floor(f), t = f - fl;
	const int2 last = int2(srcW, srcH) - 1;
	const int2 p0 = clamp(int2(fl), int2(0, 0), last), p1 = clamp(int2(fl) + 1, int2(0, 0), last);
	const uint4 s00 = At(p0), s10 = At(int2(p1.x, p0.y)), s01 = At(int2(p0.x, p1.y)), s11 = At(p1);
	const float4 w = float4((1.0 - t.x) * (1.0 - t.y), t.x * (1.0 - t.y), (1.0 - t.x) * t.y, t.x * t.y);
	uint4 o;
	[unroll] for (uint k = 0; k < 4; k++)
		o[k] = Pack(w.x * Unpack(s00[k]) + w.y * Unpack(s10[k]) + w.z * Unpack(s01[k]) + w.w * Unpack(s11[k]));
	Dst[p] = o;
}
