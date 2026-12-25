// Cleaner UI where something changes the colors after the game has given its image without interface: that image with the change, as it was
// learnt (src/TunedColors.h, Map::Pack), and wherever the shown one is the same but for a bit, the shown one itself
#define RS "RootConstants(num32BitConstants=2, b0), DescriptorTable(SRV(t0, numDescriptors=3), UAV(u0))"

cbuffer Extent : register(b0) { uint2 size; };
Texture2D<float4> shown : register(t0);
Texture2D<float4> bare : register(t1);
ByteAddressBuffer map : register(t2);
RWTexture2D<float4> matched : register(u0);

static const uint Steps = 64, Side = 17, Curves = 4, Cube = Curves + Steps * 3;

// Between SDR's primaries and HDR10's, near enough for the curves and the cube to do the rest (TunedColors::Changes)
float3 Change(float3 color, uint change)
{
	if (change == 0)
		return color;
	const float power = change == 1 ? 2.2 : 4.0;
	const float3x3 to2020 = float3x3(0.627404, 0.329283, 0.043313, 0.069097, 0.919540, 0.011362, 0.016391, 0.088013, 0.895595);
	const float3x3 to709 = float3x3(1.660491, -0.587641, -0.072850, -0.124550, 1.132900, -0.008349, -0.018151, -0.100579, 1.118730);
	const float3 linear_ = pow(color, power);
	return pow(saturate(change == 1 ? mul(to2020, linear_) : mul(to709, linear_)), 1.0 / power);
}

float Curve(uint channel, float value)
{
	const float x = value * Steps;
	const uint k = min(uint(x), Steps - 1), ends = map.Load((Curves + channel * Steps + k) * 4);
	return lerp(float(ends & 0xFFFF), float(ends >> 16), x - k) / 65535.0;
}

float3 Left(uint at)
{
	const uint value = map.Load((Cube + at) * 4);
	return float3(value & 0x7FF, value >> 11 & 0x7FF, value >> 22) / float3(1023.0, 1023.0, 511.0) * 0.25 - 0.25;
}

// What the curves leave, between the four corners of the tetrahedron that the color is in
float3 Rest(float3 color)
{
	const float3 y = color * (Side - 1);
	const uint3 at = min(uint3(y), Side - 2), next = uint3(1, Side, Side * Side);
	const float3 f = y - at;
	const uint start = dot(at, next), end = start + 1 + Side + Side * Side;
	const float high = max(f.x, max(f.y, f.z)), low = min(f.x, min(f.y, f.z)), middle = f.x + f.y + f.z - high - low;
	const uint first = f.x >= f.y && f.x >= f.z ? next.x : f.y >= f.z ? next.y : next.z;
	const uint last = f.z <= f.x && f.z <= f.y ? next.z : f.y <= f.x ? next.y : next.x;
	return (1.0 - high) * Left(start) + (high - middle) * Left(start + first) + (middle - low) * Left(end - last) + low * Left(end);
}

float Light(int2 at) { return dot(saturate(bare.Load(int3(clamp(at, 0, int2(size) - 1), 0)).rgb), float3(0.25, 0.5, 0.25)); }

[RootSignature(RS)]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
	if (any(id.xy >= size))
		return;
	const float3 own = saturate(bare.Load(int3(id.xy, 0)).rgb), seen = shown.Load(int3(id.xy, 0)).rgb;
	const float3 changed = Change(own, map.Load(8)), curved = float3(Curve(0, changed.r), Curve(1, changed.g), Curve(2, changed.b));
	const float3 color = saturate(curved + Rest(curved)), off = abs(color - seen);
	const float most = max(off.r, max(off.g, off.b));
	const float2 slack = asfloat(map.Load2(0));
	bool same = most < slack.x;
	[branch] if (!same && most < slack.x + slack.y)
	{
		const int2 at = int2(id.xy);
		const float here = dot(own, float3(0.25, 0.5, 0.25));
		const float4 around = float4(Light(at - int2(1, 0)), Light(at + int2(1, 0)), Light(at - int2(0, 1)), Light(at + int2(0, 1)));
		const float2 ends = float2(min(min(around.x, around.y), min(around.z, around.w)), max(max(around.x, around.y), max(around.z, around.w)));
		same = most < slack.x + slack.y * (max(ends.y, here) - min(ends.x, here));
	}
	matched[id.xy] = float4(same ? seen : color, 1.0);
}
