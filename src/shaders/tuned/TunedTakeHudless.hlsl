// A few pixels, all over the frame, of the shown image and of the game's one without interface, for the CPU to learn how the colors change
// from one to the other (src/TunedColors.h, Sample)
#define RS "RootConstants(num32BitConstants=7, b0), DescriptorTable(SRV(t0, numDescriptors=2), UAV(u0))"

cbuffer Grid : register(b0) { uint2 size; uint2 count; uint2 first; uint apart; };
Texture2D<float4> shown : register(t0);
Texture2D<float4> bare : register(t1);
RWByteAddressBuffer taken : register(u0);

float Light(int2 at) { return dot(saturate(bare.Load(int3(clamp(at, 0, int2(size) - 1), 0)).rgb), float3(0.25, 0.5, 0.25)); }

uint Packed(float3 color)
{
	const uint3 value = uint3(saturate(color) * 1023.0 + 0.5);
	return value.r | value.g << 10 | value.b << 20;
}

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= count))
		return;
	const int2 at = int2(first + id.xy * apart);
	const float here = Light(at);
	const float4 around = float4(Light(at - int2(1, 0)), Light(at + int2(1, 0)), Light(at - int2(0, 1)), Light(at + int2(0, 1)));
	const float2 ends = float2(min(min(around.x, around.y), min(around.z, around.w)), max(max(around.x, around.y), max(around.z, around.w)));
	taken.Store3((id.y * count.x + id.x) * 12, uint3(Packed(bare.Load(int3(at, 0)).rgb), Packed(shown.Load(int3(at, 0)).rgb),
		asuint(max(ends.y, here) - min(ends.x, here))));
}
