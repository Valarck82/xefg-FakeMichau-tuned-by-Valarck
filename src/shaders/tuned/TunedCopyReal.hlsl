// One full back buffer read, two stores. The caller admits only identical linear UNORM
// views with at most 10 bits per channel. No filtering, color conversion or alpha changes.
#define RS "RootConstants(num32BitConstants=2, b0), DescriptorTable(SRV(t0), UAV(u0, numDescriptors=2))"

cbuffer Extent : register(b0) { uint2 size; };
Texture2D<float4> source : register(t0);
RWTexture2D<float4> history : register(u0);
RWTexture2D<float4> realOutput : register(u1);

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= size))
		return;
	float4 pixel = source.Load(int3(id.xy, 0));
	history[id.xy] = pixel;
	realOutput[id.xy] = pixel;
}
