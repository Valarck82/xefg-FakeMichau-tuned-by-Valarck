// Cleaner UI, once per pair: the middle of the game's two images without interface (FrameGenerator's copies of it, as they are in the
// texture) for the blend (SharpBlend.hlsl's CENTRE), and where the real frames differ from them

cbuffer Constants : register(b0)
{
	uint2 size;
	uint2 centreFrom;
	uint centreSide;
	uint format; // 0: 8 bits red first, 1: 8 bits blue first, 2: 10 bits
};

ByteAddressBuffer olderBare : register(t0);
ByteAddressBuffer newerBare : register(t1);
Texture2D<float4> previous : register(t2);
Texture2D<float4> next : register(t3);
RWByteAddressBuffer still : register(u0);

#include "XeFGCentre.hlsli"

groupshared uint count;

float3 Read(ByteAddressBuffer bare, uint2 p)
{
	const uint word = bare.Load((p.y * centreSide + p.x) << 2);
	if (format == 2)
		return Unpacked10(word);
	const float3 color = float3(word & 255, word >> 8 & 255, word >> 16 & 255) / 255.0;
	return format == 1 ? color.bgr : color;
}

uint Packed10(float3 color)
{
	const uint3 v = uint3(round(saturate(color) * 1023.0));
	return v.x | v.y << 10 | v.z << 20;
}

[RootSignature("RootConstants(num32BitConstants=6, b0), DescriptorTable(SRV(t2)), DescriptorTable(SRV(t3)), SRV(t0), SRV(t1), UAV(u0)")]
[numthreads(8, 8, 1)]
void main(uint3 group : SV_GroupID, uint3 id : SV_DispatchThreadID, uint thread : SV_GroupIndex)
{
	if (thread == 0)
		count = 0;
	GroupMemoryBarrierWithGroupSync();

	const float3 bare0 = Read(olderBare, id.xy), bare1 = Read(newerBare, id.xy);
	const int3 at = int3(centreFrom + id.xy, 0);
	const float differs = max(Largest(abs(previous.Load(at).rgb - bare0)), Largest(abs(next.Load(at).rgb - bare1)));
	if (differs > Apart)
		InterlockedAdd(count, 1);

	const uint pixel = id.y * centreSide + id.x;
	still.Store((BareAt(0) + pixel) << 2, Packed10(bare0));
	still.Store((BareAt(1) + pixel) << 2, Packed10(bare1));
	GroupMemoryBarrierWithGroupSync();

	if (thread == 0)
		still.Store((TilesAt() + group.y * (centreSide >> 3) + group.x) << 2, count);
}
