#include "FrameGenerator.h"
#include "Diagnostics.h"
#include "RealVendor.h"
#include "WaveMatrix.h"
#include "D3D12OnVk.h"
#include "TunedColors.h"
#include "TunedMap.h"
#include "Log.h"
#include "NetworkPort.h"
#include "NvCuda.h"
#include "Plugin.h"
#include "Util.h"
#include "Vkd3d.h"
#include "XeFGModel16.h"
#include "XeFGModels.h"
#include "shaders/Distort.h"
#include "shaders/HalfInputs.h"
#include "shaders/HdrConvert.h"
#include "shaders/tuned/TunedScaledInputs.h"
#include "shaders/tuned/TunedCopyReal.h"
#include "shaders/tuned/TunedMatchHudless.h"
#include "shaders/tuned/TunedTakeHudless.h"

#include <DirectXMath.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <deque>
#include <format>
#include <map>
#include <mutex>
#include <new>
#include <numbers>
#include <optional>
#include <span>
#include <string>
#include <system_error>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

using namespace DirectX;

// States of the DLSSG resources when EvaluateFeature is called (same as dlssg-to-fsr3 assumes)
constexpr auto BackbufferState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto InputState = D3D12_RESOURCE_STATE_COPY_DEST; // depth, mvecs, hudless
constexpr auto OutputState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

// What XeFG wants for its inputs, our copies always rest in this state
constexpr auto XeFGInputState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

// XeFG's model override is one for the process, and the model tables XeFGModel16 adds to are read while a context is
// created: one creation at a time
static std::mutex creation;

#include "TunedMatch.inl"

FrameGenerator::Context::Context()
{
	Plugin::hudlessColors = Plugin::HudlessColors::Own; // its first images are the game's
	Plugin::hudlessTrust = 0, Plugin::hudlessRough = Plugin::hudlessHeld = false;
}

FrameGenerator::Context::~Context()
{
	if (handle)
	{
		if (auto result = XeFG::Destroy(handle); result != XEFGD_RESULT_SUCCESS)
			Log::Warn("XeFG Destroy error: {}", result);
	}
}


// Per-dispatch timing for the evaluation list only. OptiScaler's capture may run on another queue.
namespace Spans
{
	constexpr uint32_t Slots = 8, PerSlot = 16;
	struct Slot
	{
		bool pending = false;
		std::vector<const char*> labels;
	};
	bool read = false, on = false, failed = false;
	ID3D12Device* device = nullptr;
	ComPtr<ID3D12QueryHeap> heap;
	ComPtr<ID3D12Resource> readback;
	uint64_t frequency = 0;
	Slot slots[Slots];
	uint32_t next = 0;
	Slot* open = nullptr;
	ID3D12GraphicsCommandList* list = nullptr;
	std::map<std::string, std::pair<double, uint32_t>> stats;
	uint32_t evaluations = 0;
	double total = 0.0;
	auto since = std::chrono::steady_clock::now();

	static void Collect(uint32_t index)
	{
		auto& slot = slots[index];
		if (!slot.pending)
			return;
		slot.pending = false;
		const uint32_t count = uint32_t(slot.labels.size());
		const D3D12_RANGE range{ index * PerSlot * sizeof(uint64_t), (index * PerSlot + count) * sizeof(uint64_t) };
		uint64_t* ticks = nullptr;
		if (count < 2 || FAILED(readback->Map(0, &range, reinterpret_cast<void**>(&ticks))))
			return;
		std::vector<uint64_t> t(ticks + index * PerSlot, ticks + index * PerSlot + count);
		const D3D12_RANGE nothing{};
		readback->Unmap(0, &nothing);
		const double toMs = 1000.0 / double(frequency);
		if (!t.front() || t.back() <= t.front() || double(t.back() - t.front()) * toMs > 1000.0)
			return;
		for (uint32_t i = 1; i < count; i++)
		{
			auto& stat = stats[slot.labels[i]];
			stat.first += t[i] >= t[i - 1] ? double(t[i] - t[i - 1]) * toMs : 0.0;
			stat.second++;
		}
		total += double(t.back() - t.front()) * toMs;
		evaluations++;
		if (std::chrono::steady_clock::now() - since > std::chrono::seconds(10))
		{
			Log::Info("Profile (dll's evaluation): {} evaluations, {:.3f} ms each in all, OptiScaler's figure", evaluations,
				total / evaluations);
			for (const auto& [label, stat] : stats)
				Log::Info("Profile (dll's evaluation): {:>8.1f} us  {}{}", stat.first * 1000.0 / stat.second, label,
					stat.second != evaluations ? std::format("  (in {} of them)", stat.second) : std::string());
			stats.clear(), evaluations = 0, total = 0.0, since = std::chrono::steady_clock::now();
		}
	}

	static void Mark(const char* label)
	{
		if (!open || open->labels.size() >= PerSlot)
			return;
		list->EndQuery(heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, uint32_t(open - slots) * PerSlot + uint32_t(open->labels.size()));
		open->labels.push_back(label);
	}

	static void Begin(ID3D12Device* d, ID3D12GraphicsCommandList* l)
	{
		// The tab's per-dispatch profile switch (DLSSG_TO_XEFG_PROFILE=1 at start)
		read = true;
		on = Plugin::options.profile;
		if (!on || failed || !d || !l)
			return;
		if (!heap || device != d)
		{
			heap.Reset(), readback.Reset();
			for (auto& slot : slots)
				slot = {};
			device = d;
			ComPtr<ID3D12CommandQueue> queue;
			const D3D12_COMMAND_QUEUE_DESC queueDesc{ D3D12_COMMAND_LIST_TYPE_DIRECT };
			const D3D12_QUERY_HEAP_DESC heapDesc{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Slots * PerSlot };
			const D3D12_HEAP_PROPERTIES heapProperties{ D3D12_HEAP_TYPE_READBACK };
			const D3D12_RESOURCE_DESC bufferDesc{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, Slots * PerSlot * sizeof(uint64_t), 1, 1,
				1, DXGI_FORMAT_UNKNOWN, { 1, 0 }, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
			if (FAILED(d->CreateCommandQueue(&queueDesc, IID_PPV_ARGS(&queue))) ||
				FAILED(queue->GetTimestampFrequency(&frequency)) || !frequency ||
				FAILED(d->CreateQueryHeap(&heapDesc, IID_PPV_ARGS(&heap))) ||
				FAILED(d->CreateCommittedResource(&heapProperties, D3D12_HEAP_FLAG_NONE, &bufferDesc,
					D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&readback))))
			{
				Log::Warn("Profile: no timestamp queries on the game's device, the dll's copies aren't measured");
				heap.Reset(), readback.Reset();
				failed = true;
				return;
			}
		}
		Collect(next);
		open = &slots[next];
		open->labels.clear();
		list = l;
		Mark("begin");
	}

	static void End(const char* label)
	{
		if (!open)
			return;
		Mark(label);
		const uint32_t index = uint32_t(open - slots);
		list->ResolveQueryData(heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, index * PerSlot, UINT(open->labels.size()),
			readback.Get(), index * PerSlot * sizeof(uint64_t));
		open->pending = true;
		open = nullptr;
		next = (next + 1) % Slots;
	}

	// As NetworkPort.cpp's Profile::Release
	static void Release(ID3D12Device* d)
	{
		if (device != d)
			return;
		heap.Reset(), readback.Reset();
		for (auto& slot : slots)
			slot = {};
		device = nullptr, open = nullptr, list = nullptr;
		failed = false;
	}
} // namespace Spans

void FrameGenerator::ReleaseProfile(ID3D12Device* device) { Spans::Release(device); }

static void XeFGLogCallback(const char* message, xefgd_logging_level_t level, void*)
{
	switch (level)
	{
	case XEFGD_LOGGING_LEVEL_ERROR:
		Log::Error("XeFG: {}", message);
		break;
	case XEFGD_LOGGING_LEVEL_WARNING:
		Log::Warn("XeFG: {}", message);
		break;
	default:
		Log::Info("XeFG: {}", message);
		break;
	}
}

static ComPtr<ID3D12Resource> CreateTexture(ID3D12Device* device, D3D12_RESOURCE_DESC desc,
	D3D12_RESOURCE_STATES state, const wchar_t* name)
{
	ComPtr<ID3D12Resource> texture;
	D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_DEFAULT };

	// desc tends to come from a texture of the game's, whose alignment and layout describe how that one was placed:
	// a committed texture can be refused them
	desc.Alignment = 0;
	desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;

	if (HRESULT hr = device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
		IID_PPV_ARGS(&texture));
		FAILED(hr))
	{
		Log::Error("CreateCommittedResource error: {:X} ({}x{}, format: {}, flags: {:X}, mips: {}, array: {}, samples: {})",
			(uint32_t)hr, desc.Width, desc.Height, (uint32_t)desc.Format, (uint32_t)desc.Flags, desc.MipLevels,
			desc.DepthOrArraySize, desc.SampleDesc.Count);
		return nullptr;
	}

	texture->SetName(name);
	return texture;
}

// Depth copies become plain color textures where the format allows, anything can read those through SRVs
static void MakeReadableDepth(D3D12_RESOURCE_DESC& desc)
{
	switch (desc.Format)
	{
	case DXGI_FORMAT_R32_TYPELESS:
	case DXGI_FORMAT_D32_FLOAT:
	case DXGI_FORMAT_R16_TYPELESS:
	case DXGI_FORMAT_D16_UNORM:
		desc.Format = TypedFormat(desc.Format);
		desc.Flags &= ~D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
		break;
	// Streamline's copy of the game's depth (Cyberpunk 2077), from upstream's 825dc3b: the floats' bits. XeFG would read them through a view
	// of integers. The passes that resize depth don't take it (DepthViewFormat)
	case DXGI_FORMAT_R32_UINT:
		desc.Format = DXGI_FORMAT_R32_FLOAT;
		break;
	default:
		break;
	}
}

// The flags a copy keeps from its source. The rest say how the game made and shares its texture (tight alignment,
// cross adapter, video...), and can make a committed texture invalid
constexpr D3D12_RESOURCE_FLAGS CopyFlags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET |
	D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

// A texture of desc in XeFGInputState: texture when it is one, else a fresh one
static bool Ensure(ID3D12Device* device, ComPtr<ID3D12Resource>& texture, const D3D12_RESOURCE_DESC& desc)
{
	if (texture)
	{
		auto current = texture->GetDesc();

		// The old one can still be in use by the GPU
		if (current.Width != desc.Width || current.Height != desc.Height || current.Format != desc.Format ||
			(current.Flags & CopyFlags) != desc.Flags)
		{
			DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(texture)));
		}
	}

	if (!texture)
		texture = CreateTexture(device, desc, XeFGInputState, L"dlssg-to-xefg input copy");

	return texture != nullptr;
}

// The format of a color's or motion vectors' copy. XeFG and Cleaner UI read the copies through views of their own format:
// - an sRGB one would give XeFG linear values, which it writes to its UNORM outputs as they are, darkening the generated
//   frames;
// - a view of a typeless one is invalid, for which Windows removes the device (887A0001).
static DXGI_FORMAT StoredFormat(DXGI_FORMAT format)
{
	switch (format)
	{
	case DXGI_FORMAT_B8G8R8X8_TYPELESS:
	case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB:
		return DXGI_FORMAT_B8G8R8X8_UNORM;
	default:
		return TypedFormat(format);
	}
}

// One barrier before and one after the independent transfers. The history, depth, motion, HUD-less
// and real output are distinct destinations. Two reads of the back buffer share its transition.
// If inputs alias in different states, finish the current group before touching the resource again.
class CaptureCopies
{
public:
	CaptureCopies(ID3D12GraphicsCommandList* list, bool batch, bool vk) : list(list), batch(batch), vk(vk) {}

	void Add(ID3D12Resource* dst, D3D12_RESOURCE_STATES dstState, ID3D12Resource* src, D3D12_RESOURCE_STATES srcState)
	{
		if (!batch)
			return Copy(list, dst, dstState, src, srcState);

		bool shared = false;
		for (uint32_t i = 0; i < count; ++i)
		{
			const auto& op = copies[i];
			if (dst == op.dst || dst == op.src || src == op.dst || (src == op.src && srcState != op.srcState) ||
				(vk && ((src != op.src && D3D12OnVk::SameImage(src, op.src)) || D3D12OnVk::SameImage(src, op.dst) ||
					D3D12OnVk::SameImage(dst, op.src) || D3D12OnVk::SameImage(dst, op.dst))))
			{
				Flush();
				shared = false;
				break;
			}
			shared |= src == op.src;
		}

		Transition(dst, dstState, D3D12_RESOURCE_STATE_COPY_DEST);
		if (!shared)
			Transition(src, srcState, D3D12_RESOURCE_STATE_COPY_SOURCE);
		copies[count++] = { dst, src, srcState };
		if (count == Capacity)
			Flush();
	}

	void Flush()
	{
		if (used)
			list->ResourceBarrier(used, barriers);
		for (uint32_t i = 0; i < count; ++i)
			list->CopyResource(copies[i].dst, copies[i].src);
		for (uint32_t i = 0; i < used; ++i)
			std::swap(barriers[i].Transition.StateBefore, barriers[i].Transition.StateAfter);
		if (used)
			list->ResourceBarrier(used, barriers);
		count = used = 0;
	}

private:
	void Transition(ID3D12Resource* resource, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
	{
		if (before == after)
			return;
		auto& b = barriers[used++];
		b = {};
		b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
		b.Transition = { resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after };
	}

	static constexpr uint32_t Capacity = 5;
	struct Op { ID3D12Resource* dst; ID3D12Resource* src; D3D12_RESOURCE_STATES srcState; };
	Op copies[Capacity];
	D3D12_RESOURCE_BARRIER barriers[2 * Capacity];
	ID3D12GraphicsCommandList* list;
	bool batch, vk;
	uint32_t count = 0, used = 0;
};

// Copies source into copy, (re)created when the source changes, the copy is left in XeFGInputState
static bool Capture(ID3D12Device* device, CaptureCopies& copies, ID3D12Resource* source,
	D3D12_RESOURCE_STATES sourceState, ComPtr<ID3D12Resource>& copy, bool isDepth = false)
{
	if (!source)
	{
		copy.Reset();
		return false;
	}

	auto desc = source->GetDesc();
	desc.Flags &= CopyFlags;

	if (isDepth)
		MakeReadableDepth(desc);
	else
		desc.Format = StoredFormat(desc.Format);

	if (!Ensure(device, copy, desc))
		return false;

	copies.Add(copy.Get(), XeFGInputState, source, sourceState);
	return true;
}

// The first time, and when it changes: Cleaner UI goes by it, and what people send tells whether a game gives it
static void LogHudless(ID3D12Resource* hudless)
{
	static int64_t logged = -1;
	static uint32_t times = 0;
	const auto desc = hudless ? hudless->GetDesc() : D3D12_RESOURCE_DESC{};
	const int64_t now = int64_t(desc.Width) << 32 | uint64_t(desc.Height) << 12 | uint64_t(desc.Format);
	if (std::exchange(logged, now) == now || ++times > 20)
		return;
	if (hudless)
		Log::Info("HUDless image: {}, {}x{}, format {}", Plugin::HudlessName(), desc.Width, desc.Height, (uint32_t)desc.Format);
	else
		Log::Info("HUDless image: none");
}

// Where OptiScaler has a set's frames written at 3X and up, for the log: the images by letters, for the first sets after the multiplier
// changes. An old image between the new ones can also come from one that isn't given, or given twice
static void LogOutputs(ID3D12Resource* output, ID3D12Resource* real, uint32_t index, uint32_t count)
{
	constexpr uint32_t Sets = 4, Changes = 6;
	static std::mutex lock;
	static std::vector<ID3D12Resource*> seen; // only compared
	static std::string line;
	static uint32_t last = 0, sets = 0, changes = 0;

	std::scoped_lock guard(lock);
	if (index == 1 && std::exchange(last, count) != count)
		sets = 0, changes += count > 1, seen.clear();
	if (count < 2 || changes > Changes || sets >= Sets)
		return;
	const auto letter = [&](ID3D12Resource* image) -> std::string
		{
			if (!image)
				return "none";
			const auto at = std::ranges::find(seen, image) - seen.begin();
			if (size_t(at) == seen.size())
				seen.push_back(image);
			return at < 26 ? std::string(1, char('A' + at)) : std::to_string(at);
		};
	if (index == 1)
		line.clear();
	line += std::format("{}{} {}{}", line.empty() ? "" : ", ", index, letter(output), real ? " (real " + letter(real) + ")" : "");
	if (index == count)
	{
		Log::Info("Outputs at {}X, set {}: {}", count + 1, ++sets, line);
		line.clear();
	}
}

// The format a shader reads a depth buffer's depth through, UNKNOWN for what isn't one
static DXGI_FORMAT DepthViewFormat(DXGI_FORMAT format)
{
	switch (format)
	{
	case DXGI_FORMAT_R32_TYPELESS:
	case DXGI_FORMAT_D32_FLOAT:
	case DXGI_FORMAT_R32_FLOAT:
		return DXGI_FORMAT_R32_FLOAT;
	case DXGI_FORMAT_R16_TYPELESS:
	case DXGI_FORMAT_D16_UNORM:
	case DXGI_FORMAT_R16_UNORM:
		return DXGI_FORMAT_R16_UNORM;
	case DXGI_FORMAT_R24G8_TYPELESS:
	case DXGI_FORMAT_D24_UNORM_S8_UINT:
		return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;
	case DXGI_FORMAT_R32G8X24_TYPELESS:
	case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
		return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
	default:
		return DXGI_FORMAT_UNKNOWN;
	}
}

// The same for motion vectors: float formats with x and y in the first two channels
static DXGI_FORMAT VectorViewFormat(DXGI_FORMAT format)
{
	switch (TypedFormat(format))
	{
	case DXGI_FORMAT_R16G16_FLOAT:
	case DXGI_FORMAT_R32G32_FLOAT:
	case DXGI_FORMAT_R16G16B16A16_FLOAT:
	case DXGI_FORMAT_R32G32B32A32_FLOAT:
		return TypedFormat(format);
	default:
		return DXGI_FORMAT_UNKNOWN;
	}
}

// The same for distortion fields, which come in low precision formats too
static DXGI_FORMAT FieldViewFormat(DXGI_FORMAT format)
{
	switch (TypedFormat(format))
	{
	case DXGI_FORMAT_R16G16B16A16_UNORM:
	case DXGI_FORMAT_R16G16B16A16_SNORM:
	case DXGI_FORMAT_R16G16_UNORM:
	case DXGI_FORMAT_R16G16_SNORM:
	case DXGI_FORMAT_R10G10B10A2_UNORM:
	case DXGI_FORMAT_R8G8B8A8_UNORM:
	case DXGI_FORMAT_R8G8B8A8_SNORM:
	case DXGI_FORMAT_R8G8_UNORM:
	case DXGI_FORMAT_R8G8_SNORM:
		return TypedFormat(format);
	default:
		return VectorViewFormat(format);
	}
}

// Whether a shader can read a texture of the game's, in a format with a view: a plain 2D one
// ponytail: on Vulkan the game's images are taken to allow sampling, a Vulkan image can't be asked for its usage
static bool Readable(const D3D12_RESOURCE_DESC& desc)
{
	return desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.SampleDesc.Count == 1 &&
		!(desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE);
}

// Whether CaptureHalf's shaders can read this depth and these motion vectors
static bool InputsReadable(ID3D12Resource* depth, ID3D12Resource* mvecs)
{
	const auto depthDesc = depth->GetDesc(), vectorDesc = mvecs->GetDesc();
	return Readable(depthDesc) && Readable(vectorDesc) && DepthViewFormat(depthDesc.Format) != DXGI_FORMAT_UNKNOWN &&
		VectorViewFormat(vectorDesc.Format) != DXGI_FORMAT_UNKNOWN;
}

// Whether CaptureHalf can lower this depth and these motion vectors, their regions in data, to half the back buffer's
// size: plain 2D textures that a shader can read as they are, each between the back buffer's size and 1.9 times smaller
// per axis. At 2 there is nothing left to lower, and just below it too little to pay for the pass. Past that,
// an upscaler's of the same size go down to 80 % per axis.
FrameGenerator::Reduce FrameGenerator::HalfUsable(ID3D12Resource* depth, ID3D12Resource* mvecs,
	const xefgd_frame_t& data) const
{
	const auto size = data.backBuffer.size;
	const auto same = [](xefgd_2d_t a, xefgd_2d_t b) { return a.x == b.x && a.y == b.y; };
	const auto vectors = data.motionVectors.size;
	// Output / input is between 1.0 and 1.9
	const auto inRange = [](uint32_t input, uint32_t output)
		{
			return input <= output && uint64_t(output) * 10 <= uint64_t(input) * 19;
		};
	const auto lowerable = [&](xefgd_2d_t input) { return inRange(input.x, size.x) && inRange(input.y, size.y); };

	Reduce reduce = Reduce::None;
	if (!halfPass.failed && lowerable(data.depth.size) && lowerable(vectors) && size.x >= 2 && size.y >= 2)
		reduce = Reduce::Half;
	else if (!scaledPass.failed && same(data.depth.size, vectors) && vectors.x <= size.x && vectors.y <= size.y &&
		!same(vectors, size) && vectors.x >= 5 && vectors.y >= 5)
		reduce = Reduce::Scaled;

	return reduce != Reduce::None && InputsReadable(depth, mvecs) ? reduce : Reduce::None;
}

// Creates pass from a shader with its root signature in it, for sets of so many views
HRESULT FrameGenerator::CreatePass(Pass& pass, D3D12_SHADER_BYTECODE shader, uint32_t views)
{
	D3D12_COMPUTE_PIPELINE_STATE_DESC pipelineDesc{};
	pipelineDesc.CS = shader;
	const D3D12_DESCRIPTOR_HEAP_DESC heapDesc{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, pass.sets * views,
		D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE };

	HRESULT hr = device->CreateRootSignature(0, shader.pShaderBytecode, shader.BytecodeLength,
		IID_PPV_ARGS(&pass.rootSignature));
	pipelineDesc.pRootSignature = pass.rootSignature.Get();

	if (SUCCEEDED(hr))
		hr = device->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&pass.heap));

	if (SUCCEEDED(hr))
		hr = device->CreateComputePipelineState(&pipelineDesc, IID_PPV_ARGS(&pass.pipeline));

	pass.failed = FAILED(hr);
	return hr;
}

// Writes source's colors into target, 16-bit HDR ones as HDR10 (toPq) or the other way around, for a target a shader can
// write and textures of the same size (shaders/HdrConvert.hlsl). base: the frame's top left in both. Both are back in
// their states afterwards
void FrameGenerator::ConvertHdr(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* target,
	D3D12_RESOURCE_STATES targetState, ID3D12Resource* source, D3D12_RESOURCE_STATES sourceState, xefgd_2d_t base, bool toPq)
{
	// Not a shader's state alone: the game's back buffer is in that one already, and D3D12OnVk only learns from a
	// transition which layout an image of the game's is in
	constexpr auto ReadState = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_COPY_SOURCE;

	const auto targetDesc = target->GetDesc();
	const uint32_t increment = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	const uint32_t first = (hdrPass.next++ % hdrPass.sets) * 2;
	auto cpu = hdrPass.heap->GetCPUDescriptorHandleForHeapStart();
	auto gpu = hdrPass.heap->GetGPUDescriptorHandleForHeapStart();
	cpu.ptr += size_t(first) * increment;
	gpu.ptr += uint64_t(first) * increment;

	D3D12_SHADER_RESOURCE_VIEW_DESC read{ TypedFormat(source->GetDesc().Format), D3D12_SRV_DIMENSION_TEXTURE2D,
		D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING };
	read.Texture2D.MipLevels = 1;
	device->CreateShaderResourceView(source, &read, cpu);
	cpu.ptr += increment;
	const D3D12_UNORDERED_ACCESS_VIEW_DESC written{ TypedFormat(targetDesc.Format), D3D12_UAV_DIMENSION_TEXTURE2D };
	device->CreateUnorderedAccessView(target, nullptr, &written, cpu);

	const uint32_t constants[5] = { (uint32_t)targetDesc.Width, targetDesc.Height, base.x, base.y, toPq };
	ID3D12DescriptorHeap* heaps[] = { hdrPass.heap.Get() };

	Barrier(cmdList, source, sourceState, ReadState);
	Barrier(cmdList, target, targetState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	cmdList->SetDescriptorHeaps(1, heaps);
	cmdList->SetComputeRootSignature(hdrPass.rootSignature.Get());
	cmdList->SetPipelineState(hdrPass.pipeline.Get());
	cmdList->SetComputeRoot32BitConstants(0, (UINT)std::size(constants), constants, 0);
	cmdList->SetComputeRootDescriptorTable(1, gpu);
	cmdList->Dispatch((constants[0] + 7) / 8, (constants[1] + 7) / 8, 1);
	Barrier(cmdList, source, ReadState, sourceState);

	if (targetState != D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
		Barrier(cmdList, target, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, targetState);
	else
	{
		D3D12_RESOURCE_BARRIER uav{ D3D12_RESOURCE_BARRIER_TYPE_UAV };
		uav.UAV.pResource = target;
		cmdList->ResourceBarrier(1, &uav);
	}
}

// Whether ConvertHdr can read a texture's colors as 16-bit HDR ones. What else a game with such a back buffer hands over
// isn't scRGB
static bool IsHdr16Color(const D3D12_RESOURCE_DESC& desc)
{
	switch (TypedFormat(desc.Format))
	{
	case DXGI_FORMAT_R16G16B16A16_FLOAT:
	case DXGI_FORMAT_R32G32B32A32_FLOAT:
	case DXGI_FORMAT_R11G11B10_FLOAT:
		return desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.SampleDesc.Count == 1;
	default:
		return false;
	}
}

// Capture for the back buffer and the HUDless color: copy is what XeFG reads, 16-bit HDR colors become HDR10 ones in it.
// Those are read straight from the game's texture, or from exact, a copy of it as it is, where that is wanted for more
// (keepExact) or a shader can't read the game's.
// On Vulkan the HUDless image is taken to allow sampling, like depth and motion vectors (HalfUsable)
bool FrameGenerator::CaptureColor(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* source,
	D3D12_RESOURCE_STATES sourceState, xefgd_2d_t base, ComPtr<ID3D12Resource>& copy, ComPtr<ID3D12Resource>& exact,
	bool keepExact)
{
	CaptureCopies copies(cmdList, false, false); // each at once
	if (!source || !Hdr16())
		return Capture(device.Get(), copies, source, sourceState, copy);

	const auto sourceDesc = source->GetDesc();
	if (!IsHdr16Color(sourceDesc))
		return false;

	if (keepExact || (sourceDesc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE))
	{
		if (!Capture(device.Get(), copies, source, sourceState, exact))
			return false;

		source = exact.Get();
		sourceState = XeFGInputState;
	}

	const D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, sourceDesc.Width, sourceDesc.Height, 1, 1,
		XeFGFormat(), { 1, 0 }, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };

	if (!Ensure(device.Get(), copy, desc))
		return false;

	ConvertHdr(cmdList, copy.Get(), XeFGInputState, source, sourceState, base, true);
	return true;
}

// A generated frame of XeFG's into the game's output, false when a texture it takes can't be created. real: the real frame,
// for a letterboxed game: XeFG writes nothing outside of the back buffer's region, there its texture has whatever it had
bool FrameGenerator::WriteOutput(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* output, ID3D12Resource* generated,
	ID3D12Resource* real, D3D12_RESOURCE_STATES realState)
{
	auto desc = output->GetDesc();

	const auto& region = context->frames[context->current].data.backBuffer;
	const bool whole = (!region.base.x && !region.base.y && region.size.x >= desc.Width && region.size.y >= desc.Height);

	// XeFG's region, or all of it
	const auto write = [&](ID3D12Resource* source)
		{
			if (whole || !real || real == output || real->GetDesc().Width != desc.Width || real->GetDesc().Height != desc.Height)
				return Copy(cmdList, output, OutputState, source, OutputState);

			Copy(cmdList, output, OutputState, real, realState);
			if (region.base.x >= desc.Width || region.base.y >= desc.Height || !region.size.x || !region.size.y)
				return;
			CopyRegion(cmdList, output, OutputState, source, OutputState, { region.base.x, region.base.y, 0,
				region.base.x + (std::min)(region.size.x, uint32_t(desc.Width) - region.base.x),
				region.base.y + (std::min)(region.size.y, desc.Height - region.base.y), 1 });
		};

	if (!Hdr16())
	{
		write(generated);
		return true;
	}

	if (whole && (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS))
	{
		ConvertHdr(cmdList, output, OutputState, generated, OutputState, {}, false);
		return true;
	}

	desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
	if (!context->converted)
		context->converted = CreateTexture(device.Get(), desc, OutputState, L"dlssg-to-xefg 16-bit output");

	if (!context->converted)
		return false;

	ConvertHdr(cmdList, context->converted.Get(), OutputState, generated, OutputState, {}, false);
	write(context->converted.Get());
	return true;
}

// Gives frame depth and motion vectors of half the back buffer's size per axis, written by a pass that reads the game's
// own (shaders/HalfInputs.hlsl), and their regions in frame.data. XeFG's motion vector splat is the costliest of its
// passes at the output's size, and it runs over the motion vectors' pixels.
//
// For inputs HalfUsable accepts. False when the pass or its textures can't be created: the caller copies them
//
// valarck, scaled: an upscaler's depth and motion vectors (at its render size) taken down to 80 % per axis by
// TunedScaledInputs, the same choice of pixel for footprints of 1 or 2 pixels per axis
//
// Same: depth and motion vectors of different sizes, which XeFG turns down, both at the smaller one per axis, but at
// least half of the depth's: as far as HalfInputs goes. A depth that is the smaller one stays as it is
bool FrameGenerator::CaptureHalf(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* depth, ID3D12Resource* mvecs,
	bool depthInverted, Frame& frame, Reduce reduce)
{
	auto& data = frame.data;
	const bool scaled = reduce == Reduce::Scaled;
	auto& halfPass = scaled ? scaledPass : this->halfPass;
	const auto depthSize = data.depth.size, vectorSize = data.motionVectors.size;
	const auto size = scaled ? vectorSize : data.backBuffer.size;
	const DXGI_FORMAT depthFormat = DepthViewFormat(depth->GetDesc().Format);
	const DXGI_FORMAT vectorFormat = VectorViewFormat(mvecs->GetDesc().Format);

	if (!halfPass.pipeline && !scaled && WaveMatrix::GroupedPasses(RealVendor::PciIds(device.Get())))
	{
		// Build 31: all threads share the farthest depths of the neighbouring blocks.
		// If the driver rejects the new kernel, retry the existing one before giving up.
		const HRESULT hr = CreatePass(halfPass, { HalfInputsGrouped, sizeof(HalfInputsGrouped) }, 4);
		if (FAILED(hr))
		{
			Log::Warn("Grouped inputs failed ({:X}), retrying the original pass", (uint32_t)hr);
			halfPass = Pass{ halfPass.sets };
		}
	}

	if (!halfPass.pipeline)
	{
		const D3D12_SHADER_BYTECODE blob = scaled ? D3D12_SHADER_BYTECODE{ TunedScaledInputs, sizeof(TunedScaledInputs) } :
			D3D12_SHADER_BYTECODE{ HalfInputs, sizeof(HalfInputs) };
		if (HRESULT hr = CreatePass(halfPass, blob, 4); FAILED(hr))
		{
			Log::Warn("{} depth and motion vectors: the pass couldn't be created ({:X}), copying them",
				scaled ? "80 %" : reduce == Reduce::Same ? "Same-size" : "Half-size", (uint32_t)hr);
			return false;
		}
	}

	// Scaled: 80 % rounded, more than half of the size (footprints of at most 2 pixels per axis)
	const auto common = [](uint32_t depth, uint32_t vectors) { return std::max(std::min(depth, vectors), (depth + 1) / 2); };
	const xefgd_2d_t half = scaled ? xefgd_2d_t{ (size.x * 4 + 2) / 5, (size.y * 4 + 2) / 5 } :
		reduce == Reduce::Same ? xefgd_2d_t{ common(depthSize.x, vectorSize.x), common(depthSize.y, vectorSize.y) } :
		xefgd_2d_t{ (size.x + 1) / 2, (size.y + 1) / 2 };
	D3D12_RESOURCE_DESC halfDesc{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, half.x, half.y, 1, 1, DXGI_FORMAT_R32_FLOAT, { 1, 0 },
		D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };

	if (!Ensure(device.Get(), frame.depth, halfDesc))
		return false;

	// XeFG stores the vectors it splats as halves itself
	halfDesc.Format = DXGI_FORMAT_R16G16_FLOAT;

	if (!Ensure(device.Get(), frame.mvecs, halfDesc))
		return false;

	const uint32_t increment = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	const uint32_t first = (halfPass.next++ % halfPass.sets) * 4;
	auto cpu = halfPass.heap->GetCPUDescriptorHandleForHeapStart();
	auto gpu = halfPass.heap->GetGPUDescriptorHandleForHeapStart();
	cpu.ptr += size_t(first) * increment;
	gpu.ptr += uint64_t(first) * increment;

	const auto view = [&](ID3D12Resource* resource, DXGI_FORMAT format, bool write)
		{
			if (write)
			{
				D3D12_UNORDERED_ACCESS_VIEW_DESC desc{ format, D3D12_UAV_DIMENSION_TEXTURE2D };
				device->CreateUnorderedAccessView(resource, nullptr, &desc, cpu);
			}
			else
			{
				D3D12_SHADER_RESOURCE_VIEW_DESC desc{ format, D3D12_SRV_DIMENSION_TEXTURE2D,
					D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING };
				desc.Texture2D.MipLevels = 1;
				device->CreateShaderResourceView(resource, &desc, cpu);
			}

			cpu.ptr += increment;
		};

	view(depth, depthFormat, false);
	view(mvecs, vectorFormat, false);
	view(frame.depth.Get(), DXGI_FORMAT_R32_FLOAT, true);
	view(frame.mvecs.Get(), DXGI_FORMAT_R16G16_FLOAT, true);

	const uint32_t halfConstants[11] = { data.depth.base.x, data.depth.base.y, data.motionVectors.base.x,
		data.motionVectors.base.y, depthSize.x, depthSize.y, vectorSize.x, vectorSize.y, half.x, half.y, depthInverted };
	const uint32_t scaledConstants[9] = { data.depth.base.x, data.depth.base.y, data.motionVectors.base.x,
		data.motionVectors.base.y, size.x, size.y, half.x, half.y, depthInverted };
	const std::span<const uint32_t> constants = scaled ? std::span<const uint32_t>(scaledConstants) : halfConstants;
	ID3D12DescriptorHeap* heaps[] = { halfPass.heap.Get() };

	// All four at once: on D3D12OnVk each call with an image of the game's is a barrier of its own
	D3D12_RESOURCE_BARRIER barriers[4]{};
	const auto transition = [&](uint32_t i, ID3D12Resource* resource, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
		{
			barriers[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
			barriers[i].Transition = { resource, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after };
		};
	transition(0, depth, InputState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
	transition(1, mvecs, InputState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
	transition(2, frame.depth.Get(), XeFGInputState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	transition(3, frame.mvecs.Get(), XeFGInputState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	cmdList->ResourceBarrier(4, barriers);
	cmdList->SetDescriptorHeaps(1, heaps);
	cmdList->SetComputeRootSignature(halfPass.rootSignature.Get());
	cmdList->SetPipelineState(halfPass.pipeline.Get());
	cmdList->SetComputeRoot32BitConstants(0, (UINT)constants.size(), constants.data(), 0);
	cmdList->SetComputeRootDescriptorTable(1, gpu);
	cmdList->Dispatch((half.x + 7) / 8, (half.y + 7) / 8, 1);
	for (auto& barrier : barriers)
		std::swap(barrier.Transition.StateBefore, barrier.Transition.StateAfter);
	cmdList->ResourceBarrier(4, barriers);

	// The vectors are still in pixels of their source
	data.motionVectorScale[0] *= (float)half.x / (float)vectorSize.x;
	data.motionVectorScale[1] *= (float)half.y / (float)vectorSize.y;
	data.depth = { nullptr, {}, half };
	data.motionVectors = { nullptr, {}, half };
	return true;
}

// Pixels of the progress bar's filled and empty parts in a format, false for the ones it isn't drawn in. The grays
// are the same in any channel order
static bool BarPixels(DXGI_FORMAT format, uint32_t& size, uint64_t& filled, uint64_t& empty)
{
	switch (TypedFormat(format))
	{
	case DXGI_FORMAT_R8G8B8A8_UNORM:
	case DXGI_FORMAT_B8G8R8A8_UNORM:
		size = 4, filled = 0xFFEBEBEB, empty = 0xFF282828;
		return true;
	case DXGI_FORMAT_R10G10B10A2_UNORM:
		size = 4, filled = 3u << 30 | 0x300u << 20 | 0x300u << 10 | 0x300u, empty = 3u << 30 | 0xC0u << 20 | 0xC0u << 10 | 0xC0u;
		return true;
	case DXGI_FORMAT_R16G16B16A16_FLOAT:
		// Halves: 0.9, 0.15, alpha 1
		size = 8, filled = 0x3C00ull << 48 | 0x3B33ull << 32 | 0x3B33ull << 16 | 0x3B33, empty = 0x3C00ull << 48 | 0x30CDull << 32 | 0x30CDull << 16 | 0x30CD;
		return true;
	default:
		return false;
	}
}

// A strip at the bottom left of target, a fifth of its width, done / total of it filled. It's copied from a small texture
// that has both parts: copies work on any output format and state the outputs are in
void FrameGenerator::DrawProgressBar(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* target, uint32_t done, uint32_t total)
{
	const auto desc = target->GetDesc();
	uint32_t pixelSize;
	uint64_t filled, empty;
	if (!total || !BarPixels(desc.Format, pixelSize, filled, empty))
		return;

	const uint32_t thickness = std::max(4u, desc.Height / 180), width = std::max(16u, uint32_t(desc.Width / 5));
	const uint32_t margin = thickness * 2;
	if (width + margin > desc.Width || 2 * thickness + margin > desc.Height)
		return;

	if (!bar.strip || bar.format != desc.Format || bar.width != width || bar.thickness != thickness)
	{
		if (bar.strip)
			DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(bar.strip)));

		D3D12_RESOURCE_DESC stripDesc{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, width, 2 * thickness, 1, 1, desc.Format, { 1, 0 },
			D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_NONE };
		auto strip = CreateTexture(device.Get(), stripDesc, D3D12_RESOURCE_STATE_COPY_DEST, L"dlssg-to-xefg progress bar");
		D3D12_PLACED_SUBRESOURCE_FOOTPRINT footprint;
		UINT64 bytes = 0;
		device->GetCopyableFootprints(&stripDesc, 0, 1, 0, &footprint, nullptr, nullptr, &bytes);

		ComPtr<ID3D12Resource> upload;
		D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_UPLOAD };
		D3D12_RESOURCE_DESC bufferDesc{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, bytes, 1, 1, 1, DXGI_FORMAT_UNKNOWN, { 1, 0 },
			D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
		uint8_t* data = nullptr;
		if (!strip || FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &bufferDesc,
			D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&upload))) || FAILED(upload->Map(0, nullptr, (void**)&data)))
			return;

		for (uint32_t y = 0; y < 2 * thickness; y++)
			for (uint32_t x = 0; x < width; x++)
				memcpy(data + footprint.Footprint.RowPitch * y + x * pixelSize, y < thickness ? &filled : &empty, pixelSize);
		upload->Unmap(0, nullptr);

		D3D12_TEXTURE_COPY_LOCATION destination{ strip.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
		D3D12_TEXTURE_COPY_LOCATION source{ upload.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
		source.PlacedFootprint = footprint;
		cmdList->CopyTextureRegion(&destination, 0, 0, 0, &source, nullptr);
		Barrier(cmdList, strip.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
		DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(upload)));

		bar = { std::move(strip), desc.Format, width, thickness };
	}

	const uint32_t filledWidth = uint32_t(uint64_t(width) * std::min(done, total) / total);
	const uint32_t x = margin, y = uint32_t(desc.Height) - margin - thickness;
	D3D12_TEXTURE_COPY_LOCATION destination{ target, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
	D3D12_TEXTURE_COPY_LOCATION source{ bar.strip.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
	Barrier(cmdList, target, OutputState, D3D12_RESOURCE_STATE_COPY_DEST);

	if (filledWidth)
	{
		D3D12_BOX box{ 0, 0, 0, filledWidth, thickness, 1 };
		cmdList->CopyTextureRegion(&destination, x, y, 0, &source, &box);
	}

	if (filledWidth < width)
	{
		D3D12_BOX box{ filledWidth, thickness, 0, width, 2 * thickness, 1 };
		cmdList->CopyTextureRegion(&destination, x + filledWidth, y, 0, &source, &box);
	}

	Barrier(cmdList, target, D3D12_RESOURCE_STATE_COPY_DEST, OutputState);
}

static xefgd_resource_t Subrect(const NGXParameter& params, const char* name, ID3D12Resource* resource)
{
	auto key = [name](const char* field) { return std::format("DLSSG.{}Subrect{}", name, field); };

	xefgd_resource_t subrect{};
	subrect.base = { params.GetOr<uint32_t>(key("BaseX").c_str(), 0), params.GetOr<uint32_t>(key("BaseY").c_str(), 0) };
	subrect.size = { params.GetOr<uint32_t>(key("Width").c_str(), 0), params.GetOr<uint32_t>(key("Height").c_str(), 0) };

	if (subrect.size.x == 0 || subrect.size.y == 0)
	{
		auto desc = resource->GetDesc();
		subrect.base = {};
		subrect.size = { (uint32_t)desc.Width, desc.Height };
	}

	return subrect;
}

// Distorts depth and motion vectors like the game's image, by the field it gives (shaders/Distort.hlsl): into
// frame.distortedDepth and distortedMvecs, both of the depth's size and left in InputState like the game's own, and their
// regions in frame.data. XeFG has no input for such a field, the two don't fit the image otherwise.
//
// From FakeMichau's 3c28bae. Never a second time: OptiScaler only distorts them for its own outputs, and where it gives the field
// to a plugin the two are still the game's.
//
// False when that can't be done: they are used undistorted
bool FrameGenerator::DistortInputs(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* field, const NGXParameter& params,
	ID3D12Resource* depth, ID3D12Resource* mvecs, Frame& frame)
{
	auto& data = frame.data;
	const auto depthDesc = depth->GetDesc(), vectorDesc = mvecs->GetDesc(), fieldDesc = field->GetDesc();
	const DXGI_FORMAT fieldFormat = FieldViewFormat(fieldDesc.Format);
	const bool integers = depthDesc.Format == DXGI_FORMAT_R32_UINT;
	// valarck: CaptureHalf doesn't take a depth of integers (Streamline's copy, MakeReadableDepth), this pass has a shader for it
	const DXGI_FORMAT depthFormat = integers ? DXGI_FORMAT_R32_UINT : DepthViewFormat(depthDesc.Format);
	const DXGI_FORMAT vectorFormat = VectorViewFormat(vectorDesc.Format);
	auto& pass = distortPasses[integers];

	static bool logged = false;
	if (!std::exchange(logged, true))
		Log::Info("The game gives a distortion field: {}x{}, format {}, for depth {}x{} and motion vectors {}x{}", fieldDesc.Width,
			fieldDesc.Height, (uint32_t)fieldDesc.Format, data.depth.size.x, data.depth.size.y, data.motionVectors.size.x,
			data.motionVectors.size.y);

	if (pass.failed)
		return false;

	if (!Readable(depthDesc) || !Readable(vectorDesc) || !Readable(fieldDesc) || depthFormat == DXGI_FORMAT_UNKNOWN ||
		vectorFormat == DXGI_FORMAT_UNKNOWN || fieldFormat == DXGI_FORMAT_UNKNOWN)
	{
		static bool warned = false;
		if (!std::exchange(warned, true))
			Log::Warn("Distortion field: a shader can't read it (format {}, flags {:X}), depth {} ({:X}) or motion vectors {} ({:X}), "
				"going without it", (uint32_t)fieldDesc.Format, (uint32_t)fieldDesc.Flags, (uint32_t)depthDesc.Format,
				(uint32_t)depthDesc.Flags, (uint32_t)vectorDesc.Format, (uint32_t)vectorDesc.Flags);
		return false;
	}

	if (!pass.pipeline)
	{
		const auto shader = integers ? D3D12_SHADER_BYTECODE{ DistortUint, sizeof(DistortUint) }
			: D3D12_SHADER_BYTECODE{ Distort, sizeof(Distort) };
		if (HRESULT hr = CreatePass(pass, shader, 5); FAILED(hr))
		{
			Log::Warn("Distortion field: the pass couldn't be created ({:X}), going without it", (uint32_t)hr);
			return false;
		}
	}

	const auto size = data.depth.size, vectorSize = data.motionVectors.size;
	D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, size.x, size.y, 1, 1, DXGI_FORMAT_R32_FLOAT, { 1, 0 },
		D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };

	if (!Ensure(device.Get(), frame.distortedDepth, desc))
		return false;

	desc.Format = DXGI_FORMAT_R16G16_FLOAT;

	if (!Ensure(device.Get(), frame.distortedMvecs, desc))
		return false;

	auto region = Subrect(params, "BidirectionalDistortionField", field);
	if (uint64_t(region.base.x) + region.size.x > fieldDesc.Width || uint64_t(region.base.y) + region.size.y > fieldDesc.Height)
		region = { nullptr, {}, { (uint32_t)fieldDesc.Width, fieldDesc.Height } };

	// Low precision formats come with a formula to convert them
	float scale = 1.0f, bias = 0.0f;
	if (params.GetOr<uint32_t>("DLSSG.BidirectionalDistortionFieldLowPrecision.IsLowPrecision", 0))
	{
		scale = params.GetOr("DLSSG.BidirectionalDistortionFieldLowPrecision.Scale", 1.0f);
		bias = params.GetOr("DLSSG.BidirectionalDistortionFieldLowPrecision.Bias", 0.0f);
	}

	const uint32_t increment = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	const uint32_t first = (pass.next++ % pass.sets) * 5;
	auto cpu = pass.heap->GetCPUDescriptorHandleForHeapStart();
	auto gpu = pass.heap->GetGPUDescriptorHandleForHeapStart();
	cpu.ptr += size_t(first) * increment;
	gpu.ptr += uint64_t(first) * increment;

	const auto read = [&](ID3D12Resource* resource, DXGI_FORMAT format)
		{
			D3D12_SHADER_RESOURCE_VIEW_DESC view{ format, D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING };
			view.Texture2D.MipLevels = 1;
			device->CreateShaderResourceView(resource, &view, cpu);
			cpu.ptr += increment;
		};
	const auto write = [&](ID3D12Resource* resource, DXGI_FORMAT format)
		{
			const D3D12_UNORDERED_ACCESS_VIEW_DESC view{ format, D3D12_UAV_DIMENSION_TEXTURE2D };
			device->CreateUnorderedAccessView(resource, nullptr, &view, cpu);
			cpu.ptr += increment;
		};

	read(depth, depthFormat);
	read(mvecs, vectorFormat);
	read(field, fieldFormat);
	write(frame.distortedDepth.Get(), DXGI_FORMAT_R32_FLOAT);
	write(frame.distortedMvecs.Get(), DXGI_FORMAT_R16G16_FLOAT);

	// The field is in the units of the motion vectors, the shader wants both in UVs
	const float toUv[2] = { data.motionVectorScale[0] / vectorSize.x, data.motionVectorScale[1] / vectorSize.y };
	const struct
	{
		xefgd_2d_t depthBase, depthSize, vectorBase, vectorSize, fieldBase, fieldSize;
		float fieldScale[2], fieldBias[2], vectorScale[2];
	} constants{ data.depth.base, size, data.motionVectors.base, vectorSize, region.base, region.size,
		{ scale * toUv[0], scale * toUv[1] }, { bias * toUv[0], bias * toUv[1] }, { toUv[0], toUv[1] } };
	static_assert(sizeof(constants) == 18 * 4);

	ID3D12DescriptorHeap* heaps[] = { pass.heap.Get() };
	ID3D12Resource* const sources[] = { depth, mvecs, field };
	ID3D12Resource* const targets[] = { frame.distortedDepth.Get(), frame.distortedMvecs.Get() };

	for (auto source : sources)
		Barrier(cmdList, source, InputState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
	for (auto target : targets)
		Barrier(cmdList, target, XeFGInputState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	cmdList->SetDescriptorHeaps(1, heaps);
	cmdList->SetComputeRootSignature(pass.rootSignature.Get());
	cmdList->SetPipelineState(pass.pipeline.Get());
	cmdList->SetComputeRoot32BitConstants(0, sizeof(constants) / 4, &constants, 0);
	cmdList->SetComputeRootDescriptorTable(1, gpu);
	cmdList->Dispatch((size.x + 7) / 8, (size.y + 7) / 8, 1);
	for (auto source : sources)
		Barrier(cmdList, source, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, InputState);
	for (auto target : targets)
		Barrier(cmdList, target, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, InputState);

	// The vectors are in pixels of the depth's size now
	data.motionVectorScale[0] = data.motionVectorScale[1] = 1.0f;
	data.depth = { nullptr, {}, size };
	data.motionVectors = { nullptr, {}, size };
	return true;
}

static XMFLOAT3 GetVector(const NGXParameter& params, const char* name)
{
	auto key = [name](const char* axis) { return std::format("DLSSG.{}{}", name, axis); };
	return { params.GetOr(key("X").c_str(), 0.0f), params.GetOr(key("Y").c_str(), 0.0f),
			 params.GetOr(key("Z").c_str(), 0.0f) };
}

// XeFG's scene change detection uses the forward axis
static void GetViewMatrix(const NGXParameter& params, float* out)
{
	const XMFLOAT3 pos = GetVector(params, "CameraPos");
	const XMFLOAT3 right = GetVector(params, "CameraRight");
	const XMFLOAT3 up = GetVector(params, "CameraUp");
	const XMFLOAT3 forward = GetVector(params, "CameraFwd");

	// All zero disables XeFG's scene change detection
	if (forward.x == 0.0f && forward.y == 0.0f && forward.z == 0.0f)
		return;

	XMVECTOR p = XMLoadFloat3(&pos);
	XMMATRIX view = { XMVectorSet(right.x, up.x, forward.x, 0.0f), XMVectorSet(right.y, up.y, forward.y, 0.0f),
					  XMVectorSet(right.z, up.z, forward.z, 0.0f),
					  XMVectorSet(-XMVectorGetX(XMVector3Dot(p, XMLoadFloat3(&right))),
								  -XMVectorGetX(XMVector3Dot(p, XMLoadFloat3(&up))),
								  -XMVectorGetX(XMVector3Dot(p, XMLoadFloat3(&forward))), 1.0f) };

	memcpy(out, view.r, sizeof(view));
}

// Near/far/fov from a perspective view to clip matrix, dlssg-to-fsr3's approach. Near and far come out in depth
// buffer order
static bool CameraFromViewToClip(const NGXParameter& params, float& cameraNear, float& cameraFar, float& fov)
{
	float(*viewToClip)[4] = nullptr;
	params.Get("DLSSG.CameraViewToClip", reinterpret_cast<void**>(&viewToClip));

	if (params.GetOr<uint32_t>("DLSSG.OrthoProjection", 0) || !viewToClip)
		return false;

	// Some games (RTX Remix ones) pass zero or identity
	float m[4][4] = {};
	if (memcmp(viewToClip, m, sizeof(m)) == 0)
		return false;

	m[0][0] = m[1][1] = m[2][2] = m[3][3] = 1.0f;
	if (memcmp(viewToClip, m, sizeof(m)) == 0)
		return false;

	const double b = viewToClip[1][1];
	const double c = viewToClip[2][2];
	const double d = viewToClip[3][2];
	const double e = viewToClip[2][3];

	if (e < 0.0)
	{
		cameraNear = (float)(c == 0.0 ? 0.0 : d / c);
		cameraFar = (float)(d / (c + 1.0));
	}
	else
	{
		cameraNear = (float)(c == 0.0 ? 0.0 : -d / c);
		cameraFar = (float)(-d / (c - 1.0));
	}

	fov = (float)(2.0 * std::atan(1.0 / b));

	return cameraNear >= 0.0f && cameraFar >= 0.0f;
}

// Unreal's executables live in Binaries\<platform> and end with -Shipping
static bool IsUnrealEngine()
{
	static const bool isUnreal = []
		{
			wchar_t path[MAX_PATH]{};
			GetModuleFileNameW(nullptr, path, MAX_PATH);
			_wcslwr_s(path);

			std::wstring_view exe = path;
			return exe.find(L"\\binaries\\win64\\") != exe.npos || exe.find(L"\\binaries\\wingdk\\") != exe.npos ||
				exe.ends_with(L"-shipping.exe");
		}();

	return isUnreal;
}

// Left handed perspective matrix (row vectors) matching the depth buffer: inverted depth swaps near and far,
// cameraFar == 0 means an infinite far plane
static void GetProjectionMatrix(const NGXParameter& params, bool depthInverted, float aspectRatio, float* out)
{
	float cameraNear = 0.0f;
	float cameraFar = 0.0f;
	float fov = 0.0f;

	// Unreal doesn't pass a correct CameraViewToClip, its separate camera values are fine
	if (!IsUnrealEngine() && CameraFromViewToClip(params, cameraNear, cameraFar, fov))
	{
		if (depthInverted)
			std::swap(cameraNear, cameraFar);
	}
	else
	{
		cameraNear = params.GetOr("DLSSG.CameraNear", 0.0f);
		cameraFar = params.GetOr("DLSSG.CameraFar", 0.0f);
		fov = params.GetOr("DLSSG.CameraFOV", 0.0f);

		// Some games pass degrees, some radians
		if (fov > 10.0f)
			fov *= std::numbers::pi_v<float> / 180.0f;
	}

	if (float paramAspectRatio = params.GetOr("DLSSG.CameraAspectRatio", 0.0f); paramAspectRatio > 0.0f)
		aspectRatio = paramAspectRatio;

	if (cameraNear <= 0.0f || cameraFar < 0.0f || fov <= 0.0f || aspectRatio <= 0.0f)
		return;

	const bool infinite = cameraFar == 0.0f;
	const float h = 1.0f / std::tan(fov * 0.5f);
	const float w = h / aspectRatio;

	// z_ndc = (a * z + b) / z
	float a;
	float b;

	if (infinite)
	{
		a = depthInverted ? 0.0f : 1.0f;
		b = depthInverted ? cameraNear : -cameraNear;
	}
	else
	{
		if (XMScalarNearEqual(cameraNear, cameraFar, 0.00001f))
			cameraFar++;

		const float range = cameraFar - cameraNear;
		a = depthInverted ? -cameraNear / range : cameraFar / range;
		b = depthInverted ? cameraNear * cameraFar / range : -cameraNear * cameraFar / range;
	}

	const float projection[16] = { w, 0, 0, 0, 0, h, 0, 0, 0, 0, a, 1, 0, 0, b, 0 };
	memcpy(out, projection, sizeof(projection));
}

// Whether an Intel GPU has XMX, by PCI device id (Mesa's iris_pci_ids.h and intel_device_info.c). cm: XeFG would run its CM
// kernels on it, which takes no more than LSC: Meteor Lake and Arrow Lake S and U have that without XMX, everything
// newer than this list surely has both. Without cm (Vulkan) the list decides
static bool HasXmx(uint32_t device, bool cm)
{
	switch (device)
	{
	case 0x7D40: case 0x7D41: case 0x7D45: case 0x7D55: case 0x7D60: case 0x7D67: case 0x7DD5:
		return false;
	case 0x7D51: case 0x7DD1:                       // Arrow Lake H
	case 0x6420: case 0x64A0: case 0x64B0:          // Lunar Lake
	case 0xFD80: case 0xFD81:                       // Wildcat Lake
		return true;
	default:
		return cm || (device >= 0x5690 && device <= 0x56C2) || // Alchemist
			(device >= 0xE200 && device <= 0xE2FF) ||          // Battlemage
			(device >= 0xB080 && device <= 0xB0BF) ||          // Panther Lake
			(device >= 0xD740 && device <= 0xD75F);            // Nova Lake
	}
}

// XeFG's own check: whether it would run its CM kernels, models 15 and 17, on device
static bool RunsCm(ID3D12Device* device)
{
	// They need Intel's D3D12 driver extension, which Vulkan doesn't have
	if (D3D12OnVk::IsDevice(device))
		return false;

	static const bool runs = [device]
		{
			// The probe goes by the adapter's vendor before it looks for Intel's extension
			RealVendor::Scope realVendor(device);
			std::scoped_lock lock(creation);
			const bool supported = XeFG::AutoModel(device) == XeFGModels::Cm;
			Log::Info("Models 15 and 17 (Intel's CM kernels) supported: {}", supported);
			return supported;
		}();
	return runs;
}

// The tab's choice as far as it can run here. Auto: 17 where XeFG runs CM kernels, whatever the count, so changing it
// keeps the context. Else 18, only on Intel GPUs without XMX the multi frame network by XeFG's own rule above one
// generated frame
int32_t FrameGenerator::PickModel(uint32_t frameCount)
{
	const bool cm = RunsCm(device.Get());
	const bool model16 = XeFGModel16::Available() && XeFGModel16::HasShaders();

	if (!autoMultiFrame)
	{
		const uint32_t gpu = RealVendor::PciIds(device.Get());
		const bool intel = gpu >> 16 == RealVendor::Intel;
		const bool xmx = intel && HasXmx(gpu & 0xFFFF, cm);
		autoMultiFrame = intel && !xmx;
		Plugin::intel = intel;
		Plugin::hasXmx = xmx;
		if (intel)
			Plugin::LeaveWarpsOff();
	}

	Plugin::cmModels = cm;
	Plugin::model16 = model16;

	const int32_t option = Plugin::options.model;
	const bool changed = std::exchange(pickedModel, option) != option;

	// Everyone else doesn't miss it
	if (!model16 && (*autoMultiFrame || option == XeFGModels::HlslMultiFrame))
	{
		static const bool logged = (Log::Info("Model 16 isn't available: it needs igxess_fg.dll of Intel's driver 101.8531 or "
			"101.8626 next to this dll, and a known libxess_fg.dll"), true);
		(void)logged;
	}

	const bool automatic = option == 0 || XeFGModels::Get(option).cm;

	if (cm && option == XeFGModels::CmMultiFrame && !Plugin::ModelFailed(option))
		return option;

	if (cm && automatic && !Plugin::ModelFailed(XeFGModels::Cm))
		return XeFGModels::Cm;

	if (!model16)
		return XeFGModels::Hlsl;

	int32_t model = option;

	if (automatic)
	{
		// Changing the network takes a new context, a visible hitch: Auto only does once the count asked for the other one
		// in this many real frames in a row, so a count that keeps changing between 1 and 2 stays with what it has
		constexpr uint32_t AutoAfter = 120;
		model = *autoMultiFrame && frameCount > 1 ? XeFGModels::HlslMultiFrame : XeFGModels::Hlsl;

		if (*autoMultiFrame && !changed && context && settings.model != model && !XeFGModels::Get(settings.model).cm &&
			++otherNetwork < AutoAfter)
			model = settings.model;
		else
			otherNetwork = 0;
	}

	if (model != XeFGModels::HlslMultiFrame)
		return XeFGModels::Hlsl;

	std::scoped_lock lock(creation);
	return XeFGModel16::Prepare() ? XeFGModels::HlslMultiFrame : XeFGModels::Hlsl;
}

// int8 wave matrices only run the default network: on native D3D12 AMD's intrinsics or LinAlg, on Vulkan the network
// port's cooperative matrix kernels; or on both the port's int8 dot product kernels, ahead of those where the device
// prefers them, or its CUDA kernels.
// Auto on an NVIDIA GPU, on either API: the CUDA kernels where they run and haven't failed, else LinAlg where the
// driver has it, else XeFG's own shaders. Only DLSSG_TO_XEFG_DOT=1 puts the dot products ahead of them, as on any GPU
static WaveMatrix::Path PickWaveMatrix(ID3D12Device* device, int32_t model)
{
	using Plugin::Xmx;
	using enum WaveMatrix::Path;

	const bool kernels = XeFGModels::Get(model).ownKernels;
	const bool cooperative = kernels && D3D12OnVk::CooperativeMatrices(device);
	const auto dot = kernels ? D3D12OnVk::IntegerDotProducts(device) : D3D12OnVk::DotProducts::None;
	const auto picked = Plugin::ForApi(Plugin::options.waveMatrices, D3D12OnVk::IsDevice(device));
	Plugin::vulkan = D3D12OnVk::IsDevice(device);
	Plugin::cooperativeMatrices = cooperative ? Xmx::Supported : Xmx::Unsupported;
	Plugin::dotProducts = dot != D3D12OnVk::DotProducts::None ? Xmx::Supported : Xmx::Unsupported;

	if (!kernels || D3D12OnVk::IsDevice(device))
	{
		// A D3D12OnVk device's CUDA kernels go through VK_NVX_binary_import
		const bool cuda = kernels && D3D12OnVk::IsDevice(device) && NvCuda::Supported(device, 0);
		// An NVIDIA GPU's cooperative matrices only run when they're picked: its kernels are the CUDA ones
		const bool nvidia = D3D12OnVk::VendorId(device) == 0x10DE;
		Plugin::amdIntrinsics = Xmx::Unsupported;
		Plugin::linAlg = Xmx::Unsupported;
		Plugin::cuda = cuda ? Xmx::Supported : Xmx::Unsupported;
		switch (picked)
		{
		case Plugin::WaveMatrices::Auto:
			return dot == D3D12OnVk::DotProducts::Preferred ? DotProduct : cuda && !NetworkPort::CudaFailed(device) ? Cuda
				: cooperative && !nvidia && !NetworkPort::MatricesFailed(device) ? CooperativeMatrix
				: dot == D3D12OnVk::DotProducts::Fallback ? DotProduct : None;
		case Plugin::WaveMatrices::Cuda:
			return cuda ? Cuda : None;
		case Plugin::WaveMatrices::CooperativeMatrix:
			return cooperative ? CooperativeMatrix : None;
		case Plugin::WaveMatrices::DotProduct:
			return dot != D3D12OnVk::DotProducts::None ? DotProduct : None;
		default:
			return None;
		}
	}

	const auto support = WaveMatrix::Prepare(device);
	const auto dots = support.dots.dots;
	Plugin::amdIntrinsics = support.amdIntrinsics ? Xmx::Supported : Xmx::Unsupported;
	Plugin::linAlg = support.linAlg ? Xmx::Supported : Xmx::Unsupported;
	Plugin::dotProducts = dots != D3D12OnVk::DotProducts::None ? Xmx::Supported : Xmx::Unsupported;
	// On vkd3d-proton also where its Vulkan device runs them: picking them moves XeFG there (Exports.cpp)
	Plugin::cuda = support.cuda || Plugin::vkd3dCuda ? Xmx::Supported : Xmx::Unsupported;

	switch (picked)
	{
	case Plugin::WaveMatrices::Auto:
		// The dot products are only preferred on RDNA2, unless DLSSG_TO_XEFG_DOT=1 says so, and the intrinsics are
		// AMD's: an NVIDIA GPU gets its CUDA kernels, then LinAlg
		return dots == D3D12OnVk::DotProducts::Preferred ? DotProduct : support.cuda && !NetworkPort::CudaFailed(device) ? Cuda
			: support.amdIntrinsics ? AmdIntrinsics : support.linAlg ? LinAlg
			: dots == D3D12OnVk::DotProducts::Fallback ? DotProduct : None;
	case Plugin::WaveMatrices::Cuda:
		return support.cuda ? Cuda : None;
	case Plugin::WaveMatrices::AmdIntrinsics:
		return support.amdIntrinsics ? AmdIntrinsics : None;
	case Plugin::WaveMatrices::LinAlg:
		return support.linAlg ? LinAlg : None;
	case Plugin::WaveMatrices::DotProduct:
		return dots != D3D12OnVk::DotProducts::None ? DotProduct : None;
	default:
		return None;
	}
}

static void SetOffers(ID3D12Device* device, int32_t model, WaveMatrix::Path waveMatrix)
{
	auto& offers = Plugin::offers;
	const bool vulkan = D3D12OnVk::IsDevice(device), port = waveMatrix != WaveMatrix::Path::None;
	const bool dots = port && waveMatrix == WaveMatrix::Path::DotProduct;

	offers.defaultNetwork = model == XeFGModels::Hlsl;
	const bool own = model == XeFGModels::Hlsl && (!vulkan || D3D12OnVk::OwnPasses(device));
	auto failed = NetworkPort::OwnPassesFailed();
	if (vulkan) // the others are of native D3D12's kernels, which one of D3D12OnVk's devices doesn't run
		failed = { .networks = failed.networks, .port = failed.port, .sharpPass = failed.sharpPass, .scale = failed.scale };
	offers.ownPasses = own && !failed.warps;
	offers.columnSplat = own && !failed.warps && !failed.splat;
	offers.sharpAlone = vulkan && D3D12OnVk::SharpAlone(device);
	offers.cleanUi = offers.sharpAlone ? model == XeFGModels::Hlsl && !failed.sharpPass : own && !failed.warps && !failed.cleanUi;
	// Apart from the ones that aren't there because the device or the network can't have them
	offers.warpsFailed = own && failed.warps;
	offers.splatFailed = own && (failed.warps || failed.splat);
	offers.cleanUiFailed = own && (failed.warps || failed.cleanUi);
	const bool modes = own && !failed.warps;
	offers.sharperFailed = modes && failed.sharper, offers.sharperHudlessFailed = modes && failed.sharperHudless;
	offers.plainFailed = modes && failed.plain, offers.plainHudlessFailed = modes && failed.plainHudless;
	offers.networksFailed = dots && failed.networks;
	offers.portFailed = port && failed.port;
	offers.sharpPassFailed = model == XeFGModels::Hlsl && failed.sharpPass;
	offers.fastNetworks = dots && !failed.networks && (vulkan ? D3D12OnVk::DotSubgroupSize(device) == 32 && !D3D12OnVk::Llpc(device) : WaveMatrix::DotWaveSize() == 32 &&
		WaveMatrix::Prepare(device).dots.dots == D3D12OnVk::DotProducts::Preferred); // NetworkPort.cpp's FastNetworks()
	offers.skipWaits = vulkan;
	offers.reuse = port || model == XeFGModels::Hlsl; // with Stock on XeFG's own networks
	offers.unetThreeQuarters = dots;
	// LinAlg's kernels are the only ones without a U-Net at 1/2
	offers.unetScale = (port ? waveMatrix != WaveMatrix::Path::LinAlg : model == XeFGModels::Hlsl) && !failed.scale;
}

// NVIDIA's driver watches shaders run and compiles them again in the background with what it saw, but not while it thinks that the CPU has no
// time for it: the same shaders then stay slow, the rewritten warp's above all. Asked for measurements at any cost it doesn't stop. That's for
// the whole device, the game's shaders too, so Advanced can turn it off. It stays asked for as long as the rewritten warp is on:
// - v18.1 to v21 left it to the driver again after a while: an RTX 5080's cost went from 0.66 to 0.95 ms within four seconds (its log)
// - v24 didn't ask: on an RTX 5080 the rewritten warp took 0.42 ms instead of 0.07, with the same shader (its logs of v23.1 and v24 BETA 2)
struct DriverRequest
{
	std::mutex mutex;
	ID3D12Device* device = nullptr; // only to be compared, it may be gone
	Microsoft::WRL::ComPtr<ID3D12Device6> asked; // the one it's asked of, for as long as it is
	bool usable = false, watched = false;
	BOOL more = FALSE;
	ULONGLONG at = 0, seen = 0; // the last time it was asked, and the last time a real frame came
	uint32_t lines = 0;

	bool Logs()
	{
		constexpr uint32_t Lines = 40;
		return lines < Lines && ++lines;
	}

	// With mutex held
	void Leave(const char* why)
	{
		if (!asked)
			return;
		asked->SetBackgroundProcessingMode(D3D12_BACKGROUND_PROCESSING_MODE_ALLOWED, D3D12_MEASUREMENTS_ACTION_KEEP_ALL, nullptr, nullptr);
		asked = nullptr;
		device = nullptr; // it may go now, and another one be at its address
		more = FALSE;
		if (Logs())
			Log::Info("Driver optimization: up to the driver again, {}", why);
	}

	// A game may stop generating frames without a word, in its menus or for good
	void Watch()
	{
		constexpr ULONGLONG IdleMs = 10000;
		if (watched)
			return;
		PinThisModule(); // the thread runs its code
		try
		{
			std::thread([this]
				{
					for (;;)
					{
						Sleep(1000);
						std::scoped_lock guard(mutex);
						if (asked && GetTickCount64() - seen > IdleMs)
							Leave("no frames are generated");
						if (!asked)
						{
							watched = false;
							return;
						}
					}
				}).detach();
			watched = true;
		}
		catch (const std::exception&) {} // it stays until the feature is released
	}
};

// Never destroyed: at process exit the device may be gone before
static DriverRequest& driver = *new DriverRequest;

// warps: whether the dll's own are what runs, which it is for
static void DriverOptimizes(ID3D12Device* device, bool warps)
{
	constexpr ULONGLONG IntervalMs = 1000, WatchMs = 60000;
	auto& state = driver;
	std::scoped_lock guard(state.mutex);

	const ULONGLONG now = GetTickCount64();
	if (state.device != device)
	{
		state.Leave("another device generates the frames");
		state.device = device;
		Microsoft::WRL::ComPtr<ID3D12DXVKInteropDevice> vkd3d; // on Linux it's not NVIDIA's D3D12 driver
		state.usable = !D3D12OnVk::IsDevice(device) && RealVendor::VendorId(device) == 0x10DE && FAILED(device->QueryInterface(IID_PPV_ARGS(&vkd3d)));
	}
	Plugin::offers.driverOptimizes = state.usable;
	if (!state.usable)
		return;

	// The log has the GPU times without it too: for a while after frame generation starts, or goes on after a menu
	if (constexpr ULONGLONG RestMs = 10000; !state.seen || now - state.seen > RestMs)
		Timing::Watch(WatchMs);
	state.seen = now;
	if (!warps)
		return state.Leave("it isn't needed");
	if (!Plugin::options.driverOptimizes)
		return state.Leave("it's turned off in the menu");
	if (state.asked && now - state.at < IntervalMs)
		return;

	Microsoft::WRL::ComPtr<ID3D12Device6> device6 = state.asked;
	if (!device6 && FAILED(device->QueryInterface(IID_PPV_ARGS(&device6))))
	{
		state.usable = false;
		return;
	}

	BOOL more = FALSE;
	const HRESULT result = device6->SetBackgroundProcessingMode(D3D12_BACKGROUND_PROCESSING_MODE_ALLOW_INTRUSIVE_MEASUREMENTS,
		D3D12_MEASUREMENTS_ACTION_KEEP_ALL, nullptr, &more);
	state.at = now;
	if (FAILED(result))
	{
		if (state.Logs())
			Log::Warn("Driver optimization: it can't be asked for ({:08X})", uint32_t(result));
		state.asked = nullptr;
		state.usable = false;
		if (FAILED(device->GetDeviceRemovedReason()))
			state.device = nullptr; // the next one is looked at, wherever it is
		return;
	}
	if ((!state.asked || !more != !state.more) && state.Logs())
	{
		Log::Info("Driver optimization: {}, the driver {}", state.asked ? "goes on" : "asked for", more ? "wants to see more frames" : "needs no more frames");
		Timing::Watch(WatchMs); // to log what comes of it. Not every time it goes on: that has the GPU timed all along
	}
	state.asked = std::move(device6);
	state.more = more;
	state.Watch();
}

void FrameGenerator::LeaveDriver()
{
	std::scoped_lock guard(driver.mutex);
	driver.Leave("frame generation is off");
	driver.device = nullptr;
	driver.seen = 0;
}

bool FrameGenerator::CreateContext()
{
	auto newContext = std::make_shared<Context>();

	if (Hdr16() && !hdrPass.pipeline)
	{
		if (HRESULT hr = CreatePass(hdrPass, { HdrConvert, sizeof(HdrConvert) }, 2); FAILED(hr))
		{
			Log::Error("16-bit HDR: the pass that converts it for XeFG couldn't be created ({:X})", (uint32_t)hr);
			return false;
		}
	}

	// XeFG reads the adapter's vendor while creating its context and pipelines
	RealVendor::Scope realVendor(device.Get());
	std::scoped_lock lock(creation);

	// Process wide, they also affect other XeFG contexts. Must happen before the context picks its model
	XeFG::SetMaxInterpolatedFrames(MaxFrames);
	XeFG::OverrideModel(settings.model);

	if (auto result = XeFG::CreateContext(device.Get(), &newContext->handle); result != XEFGD_RESULT_SUCCESS)
	{
		Log::Error("XeFG CreateContext error: {}", result);
		return false;
	}

	XeFG::SetLoggingCallback(newContext->handle, XEFGD_LOGGING_LEVEL_INFO, XeFGLogCallback);

	xefgd_init_params_t initParams{};
	initParams.outputResolution = { settings.width, settings.height };
	initParams.backBufferFormat = XeFGFormat();
	initParams.initFlags = settings.initFlags;
	initParams.maxInterpolatedFrames = MaxFrames;
	initParams.uiMode = settings.uiMode;

	Log::Info("Creating XeFG context: {}x{}, format: {}{}, flags: {:X}, ui mode: {}, model: {}", settings.width,
		settings.height, (uint32_t)XeFGFormat(), Hdr16() ? " (HDR10, converted from and to 16-bit HDR)" : "",
		settings.initFlags, settings.uiMode, settings.model);

	D3D12OnVk::ExpectOutput(device.Get(), XeFGFormat());
	const auto uploads = static_cast<XmxUploads::Mode>(Plugin::options.xmxUploads.load());
	const bool cm = XeFGModels::Get(settings.model).cm;
	Diagnostics::ContextCreated(settings.model, cm, uploads);
	if (cm)
		newContext->uploads = std::make_unique<XmxUploads::Context>(device.Get(), uploads);

	// Of the CM networks only the HLSL passes come by the hooks
	if (cm)
		WaveMatrix::HookPipelines(device.Get());

	// Init creates the network's pipelines. The dll's hooks only take the ones created
	// inside this scope, not those of another copy of the dll. Model 16's stay XeFG's own, whatever it shares with the others
	const auto result = [&]
		{
			std::optional<WaveMatrix::Scope> scope;
			if (settings.model != XeFGModels::HlslMultiFrame)
				scope.emplace();
			NetworkPort::HeapScope heap(device.Get(), settings.ownPasses);
			return XeFG::Init(newContext->handle, initParams);
		}();
	if (result != XEFGD_RESULT_SUCCESS)
	{
		Log::Error("XeFG Init error: {}", result);
		return false;
	}

	context = std::move(newContext);
	NetworkPort::ResetReuse();
	return true;
}

// A single read is exact for the matching linear UNORM views below. Keep byte copies for
// floats (NaNs/denormals), sRGB, multisampling, missing views and unsupported backends.
bool FrameGenerator::CopyRealPair(ID3D12GraphicsCommandList* list, ID3D12Resource* src, Frame& frame,
	ID3D12Resource* real)
{
	auto& pass = copyPass;
	if (pass.failed || !D3D12OnVk::IsDevice(device.Get()) || D3D12OnVk::SameImage(src, real))
		return false;
	auto desc = src->GetDesc();
	const auto dst = real->GetDesc();
	if ((desc.Format != DXGI_FORMAT_R10G10B10A2_UNORM && desc.Format != DXGI_FORMAT_R8G8B8A8_UNORM) ||
		desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || dst.Dimension != desc.Dimension ||
		desc.Width != dst.Width || desc.Height != dst.Height || desc.Format != dst.Format ||
		desc.MipLevels != 1 || dst.MipLevels != 1 || desc.DepthOrArraySize != 1 || dst.DepthOrArraySize != 1 ||
		desc.SampleDesc.Count != 1 || dst.SampleDesc.Count != 1 || (desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) ||
		!(dst.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) || !D3D12OnVk::PrepareCapture(src, real))
		return false;

	if (!pass.pipeline)
	{
		const D3D12_DESCRIPTOR_HEAP_DESC heapDesc{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, pass.sets * 3,
			D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE };
		D3D12_COMPUTE_PIPELINE_STATE_DESC pipeline{};
		pipeline.CS = { TunedCopyReal, sizeof(TunedCopyReal) };
		HRESULT hr = device->CreateRootSignature(0, TunedCopyReal, sizeof(TunedCopyReal), IID_PPV_ARGS(&pass.rootSignature));
		if (SUCCEEDED(hr))
			hr = device->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&pass.heap));
		pipeline.pRootSignature = pass.rootSignature.Get();
		if (SUCCEEDED(hr))
			hr = device->CreateComputePipelineState(&pipeline, IID_PPV_ARGS(&pass.pipeline));
		if (FAILED(hr))
		{
			pass.failed = true;
			Log::Warn("MFG copies: paired capture unavailable ({:X}), using transfers", (uint32_t)hr);
			return false;
		}
	}

	desc.Flags = (desc.Flags & CopyFlags) | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
	if (!Ensure(device.Get(), frame.backbuffer, desc))
		return false;

	const auto stride = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	const auto slot = (pass.next++ % pass.sets) * 3;
	auto cpu = pass.heap->GetCPUDescriptorHandleForHeapStart();
	auto gpu = pass.heap->GetGPUDescriptorHandleForHeapStart();
	cpu.ptr += size_t(slot) * stride;
	gpu.ptr += uint64_t(slot) * stride;
	const auto first = cpu;
	D3D12_SHADER_RESOURCE_VIEW_DESC srv{ desc.Format, D3D12_SRV_DIMENSION_TEXTURE2D,
		D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING };
	srv.Texture2D.MipLevels = 1;
	device->CreateShaderResourceView(src, &srv, cpu);
	const D3D12_UNORDERED_ACCESS_VIEW_DESC uav{ desc.Format, D3D12_UAV_DIMENSION_TEXTURE2D };
	cpu.ptr += stride;
	device->CreateUnorderedAccessView(frame.backbuffer.Get(), nullptr, &uav, cpu);
	cpu.ptr += stride;
	device->CreateUnorderedAccessView(real, nullptr, &uav, cpu);
	if (!D3D12OnVk::CaptureViewsReady(first))
	{
		pass.failed = true;
		return false;
	}

	// D3D12OnVk's barrier after the dispatch orders both stores before XeFG or the progress bar.
	const uint32_t extent[] = { uint32_t(desc.Width), desc.Height };
	ID3D12DescriptorHeap* heaps[] = { pass.heap.Get() };
	Barrier(list, frame.backbuffer.Get(), XeFGInputState, OutputState);
	list->SetDescriptorHeaps(1, heaps);
	list->SetComputeRootSignature(pass.rootSignature.Get());
	list->SetPipelineState(pass.pipeline.Get());
	list->SetComputeRoot32BitConstants(0, 2, extent, 0);
	list->SetComputeRootDescriptorTable(1, gpu);
	list->Dispatch((extent[0] + 7) / 8, (extent[1] + 7) / 8, 1);
	Barrier(list, frame.backbuffer.Get(), OutputState, XeFGInputState);
	return true;
}

// besideLastSet: cmdList is a capture list that may run on the GPU beside the last set's evaluations. cooperative: the
// set's later evaluations read the real frame from the dll's copy
bool FrameGenerator::CaptureRealFrame(ID3D12GraphicsCommandList* cmdList, const NGXParameter& params, uint32_t frameCount,
	bool besideLastSet, bool cooperative, bool batch, ID3D12Resource* real)
{
	static bool warnedCameraMotion = false;
	if (params.GetOr<uint32_t>("DLSSG.CameraMotionIncluded", 1) == 0 && !std::exchange(warnedCameraMotion, true))
		Log::Warn("DLSSG.CameraMotionIncluded is 0, the camera's motion is missing from the motion vectors");

	auto backbuffer = params.GetOr<ID3D12Resource*>("DLSSG.Backbuffer", nullptr);
	auto hudless = params.GetOr<ID3D12Resource*>("DLSSG.HUDLess", nullptr);
	Plugin::hudlessProvided = hudless != nullptr;
	// By OptiScaler's input. If its settings don't say, what comes from one of its own has one and the same matrix for both of these, unless
	// it went through Streamline, and a game that calls nvngx has one for each
	const auto toPrevious = params.GetOr<void*>("DLSSG.ClipToPrevClip", nullptr);
	const bool own = toPrevious && toPrevious == params.GetOr<void*>("DLSSG.PrevClipToClip", nullptr);
	Plugin::hudlessFrom = own || Plugin::optiInput != Plugin::HudlessFrom::OptiScaler ? Plugin::optiInput.load() : Plugin::HudlessFrom::Nvngx;
	if (hudless)
		Plugin::hudlessNvngx = Plugin::hudlessFrom == Plugin::HudlessFrom::Nvngx;
	LogHudless(hudless);

	// XeFG doesn't get it while it interpolates the UI, but Cleaner UI finds the UI by it
	const bool wantsBare = Plugin::options.uiInterpolation && Plugin::options.cleanUi && Plugin::offers.cleanUi &&
		((Plugin::options.opticalCompose && Plugin::options.fastWarp) || D3D12OnVk::SharpAlone(device.Get()));
	const auto bare = wantsBare ? hudless : nullptr;

	if (Plugin::options.uiInterpolation)
		hudless = nullptr;

	auto depth = params.GetOr<ID3D12Resource*>("DLSSG.Depth", nullptr);
	auto mvecs = params.GetOr<ID3D12Resource*>("DLSSG.MVecs", nullptr);
	auto output = params.GetOr<ID3D12Resource*>("DLSSG.OutputInterpolated", nullptr);

	const bool depthInverted = params.GetOr<uint32_t>("DLSSG.DepthInverted", 0) != 0;

	Settings wanted;
	auto outputDesc = output->GetDesc();
	wanted.width = (uint32_t)outputDesc.Width;
	wanted.height = outputDesc.Height;
	wanted.format = TypedFormat(outputDesc.Format);

	// XeFG tells the UI by comparing the two colors, in the same encoding
	if (hudless && wanted.format == DXGI_FORMAT_R16G16B16A16_FLOAT && !IsHdr16Color(hudless->GetDesc()))
	{
		static const bool logged = (Log::Warn("The HUDless color's format {} isn't 16-bit HDR like the back buffer's, it's "
			"left out", (uint32_t)hudless->GetDesc().Format), true);
		(void)logged;
		hudless = nullptr;
	}

	wanted.initFlags = (depthInverted ? XEFGD_INIT_FLAG_INVERTED_DEPTH : 0) |
		(params.GetOr<uint32_t>("DLSSG.MvecJittered", 0) ? XEFGD_INIT_FLAG_JITTERED_MV : 0);
	wanted.uiMode = hudless ? XEFGD_UI_MODE_BACKBUFFER_HUDLESS : XEFGD_UI_MODE_AUTO;
	NetworkPort::LogDevice(device.Get(), mvecs);
	wanted.model = PickModel(frameCount);
	wanted.waveMatrix = PickWaveMatrix(device.Get(), wanted.model);
	SetOffers(device.Get(), wanted.model, wanted.waveMatrix);
	// 16-bit HDR is HDR10 for XeFG (Hdr16). Not for other formats, which the dll's kernels don't write. Only what asks for them first makes a new context: turning them off and on again is a matter of not using them
	const auto ownPasses = [&] { return !D3D12OnVk::IsDevice(device.Get()) &&
		(wanted.format == DXGI_FORMAT_R8G8B8A8_UNORM || wanted.format == DXGI_FORMAT_B8G8R8A8_UNORM ||
			wanted.format == DXGI_FORMAT_R10G10B10A2_UNORM || wanted.format == DXGI_FORMAT_R16G16B16A16_FLOAT) &&
		(settings.ownPasses || (Plugin::options.opticalCompose && Plugin::options.fastWarp)); };
	wanted.ownPasses = wanted.model == XeFGModels::Hlsl && ownPasses();
	// Not where XeFG couldn't start, as no frames come of it
	DriverOptimizes(device.Get(), !(createFailed && wanted == settings) && wanted.ownPasses && Plugin::offers.ownPasses && Plugin::options.opticalCompose && Plugin::options.fastWarp);
	static bool ownLogged = false;
	if (const bool optical = Plugin::options.opticalCompose, fast = Plugin::options.fastWarp; !ownLogged && (optical || fast) &&
		!wanted.ownPasses && wanted.model == XeFGModels::Hlsl && !D3D12OnVk::IsDevice(device.Get()))
	{
		ownLogged = true;
		Log::Info("Optical warp in composition and Rewritten warp: XeFG's own run, {}", optical && fast ?
			std::format("the dll's don't write the output's format, {}", (uint32_t)wanted.format) : "on D3D12 each needs the other one on too");
	}

	if (wanted != settings)
	{
		settings = wanted;
		createFailed = false;

		if (context)
			DeferredDestroy::Add(std::move(context));
	}

	if (!context && !createFailed)
	{
		createFailed = !CreateContext();

		// Where only the network can't start the next simpler one runs from now on: 15 needs Intel's extension like 17, and
		// 16 is put together at runtime
		std::vector<int32_t> failed;
		while (createFailed && settings.model != XeFGModels::Hlsl)
		{
			failed.push_back(settings.model);
			settings.model = settings.model == XeFGModels::CmMultiFrame && !Plugin::ModelFailed(XeFGModels::Cm) ? XeFGModels::Cm
				: XeFGModels::Hlsl;
			settings.waveMatrix = PickWaveMatrix(device.Get(), settings.model);
			settings.ownPasses = settings.model == XeFGModels::Hlsl && ownPasses(); // or the next real frame would make a new context for them
			createFailed = !CreateContext();
		}

		if (createFailed)
			settings = wanted;
		else
		{
			for (int32_t model : failed)
			{
				Log::Warn("Model {} couldn't start, model {} runs instead from now on", model, settings.model);
				if (model == XeFGModels::HlslMultiFrame)
					XeFGModel16::Disable();
				else
					Plugin::SetModelFailed(model);
			}
		}
	}

	if (!context)
	{
		if (real)
			Copy(cmdList, real, OutputState, backbuffer, BackbufferState);
		return false;
	}

	XeFG::SetDebugLines(Plugin::options.debugLines);

	// The real frame goes where the last set's evaluations don't read: not the current one, and beside them not the
	// previous one either. Otherwise the first two take turns
	uint32_t next = 0;
	while (next == context->current || (besideLastSet && next == context->previous))
		next++;

	context->previous = std::exchange(context->current, next);
	auto& frame = context->frames[context->current];
	auto& previous = context->frames[context->previous];

	auto& data = frame.data;
	data = {};
	data.backBuffer = Subrect(params, "Backbuffer", backbuffer);
	data.depth = Subrect(params, "Depth", depth);
	data.motionVectors = Subrect(params, "MVecs", mvecs);

	const auto sameSize = [&data]
		{
			return data.depth.size.x == data.motionVectors.size.x && data.depth.size.y == data.motionVectors.size.y;
		};
	if (!sameSize())
	{
		// One of them may be told larger than its texture
		const auto clamp = [](xefgd_resource_t& region, const D3D12_RESOURCE_DESC& desc)
			{
				if (region.base.x < desc.Width && region.base.y < desc.Height)
					region.size = { std::min(region.size.x, (uint32_t)desc.Width - region.base.x),
						std::min(region.size.y, desc.Height - region.base.y) };
			};
		clamp(data.depth, depth->GetDesc());
		clamp(data.motionVectors, mvecs->GetDesc());
	}

	// Unlike Streamline's constant, the NGX parameter already converts to pixels
	data.motionVectorScale[0] = params.GetOr("DLSSG.MvecScaleX", 1.0f);
	data.motionVectorScale[1] = params.GetOr("DLSSG.MvecScaleY", 1.0f);

	if (data.motionVectorScale[0] == 0.0f || data.motionVectorScale[1] == 0.0f)
		data.motionVectorScale[0] = data.motionVectorScale[1] = 1.0f;

	// Only a requested real output on the first call can share the capture. Other indices
	// still deliver their own OutputReal in Evaluate, even with interpolation off.
	const bool paired = real && !Hdr16() && CopyRealPair(cmdList, backbuffer, frame, real);
	CaptureCopies copies(cmdList, batch, batch && D3D12OnVk::IsDevice(device.Get()));
	if (real && !paired)
		copies.Add(real, OutputState, backbuffer, BackbufferState);
	bool captured = paired;
	if (Hdr16())
	{
		copies.Flush(); // the conversion changes the back buffer's state itself
		captured = CaptureColor(cmdList, backbuffer, BackbufferState, data.backBuffer.base, frame.backbuffer,
			frame.exactBackbuffer, cooperative);
	}
	else if (!paired)
		captured = Capture(device.Get(), copies, backbuffer, BackbufferState, frame.backbuffer);

	// Ahead of everything that reads the two. From here on they are the distorted ones, in the same state
	const auto field = params.GetOr<ID3D12Resource*>("DLSSG.BidirectionalDistortionField", nullptr);
	const bool distorted = field && DistortInputs(cmdList, field, params, depth, mvecs, frame);
	if (distorted)
	{
		depth = frame.distortedDepth.Get();
		mvecs = frame.distortedMvecs.Get();
	}

	const bool inputPasses = XeFGModels::Get(settings.model).smallInputs;
	const Reduce reduce = inputPasses ? HalfUsable(depth, mvecs, data) : Reduce::None;
	const bool halfUsable = reduce != Reduce::None;
	Plugin::halfInputsUsable = halfUsable;

	// XeFG splats at the motion vectors' size where they are smaller than the output, an upscaler's as much as lowered
	// ones, and its own splat loses edges there (shaders/XeFGSplatPadded.hlsl)
	const auto smallInputs = [&data]
		{
			return data.motionVectors.size.x < data.backBuffer.size.x && data.motionVectors.size.y < data.backBuffer.size.y;
		};
	const xefgd_2d_t sourceVectors = data.motionVectors.size, sourceDepth = data.depth.size; // CaptureHalf puts the reduced size in data
	Reduce now = halfUsable && Plugin::options.halfInputs && CaptureHalf(cmdList, depth, mvecs, depthInverted, frame, reduce) ?
		reduce : Reduce::None;

	// XeFG turns down every frame whose depth and motion vectors have different sizes, like an upscaler's depth with
	// motion vectors of the output's size
	if (now == Reduce::None && !sameSize())
	{
		if (!halfPass.failed && InputsReadable(depth, mvecs) &&
			CaptureHalf(cmdList, depth, mvecs, depthInverted, frame, Reduce::Same))
			now = Reduce::Same;
		else
		{
			static const bool warned = (Log::Warn("Depth {}x{} and motion vectors {}x{}: they can't be given the same size (formats {} "
				"and {}), XeFG doesn't take them", sourceDepth.x, sourceDepth.y, sourceVectors.x, sourceVectors.y,
				(uint32_t)depth->GetDesc().Format, (uint32_t)mvecs->GetDesc().Format), true);
			(void)warned;
		}
	}
	frame.halved = now != Reduce::None;

	// valarck: once each time the reduction starts or changes
	static Reduce logged = Reduce::None;

	if (now != logged)
	{
		logged = now;

		if (now == Reduce::Same)
			Log::Info("Depth {}x{} and motion vectors {}x{} -> {}x{} both, vector scale {} {}", sourceDepth.x, sourceDepth.y,
				sourceVectors.x, sourceVectors.y, data.motionVectors.size.x, data.motionVectors.size.y,
				data.motionVectorScale[0], data.motionVectorScale[1]);
		else if (now != Reduce::None)
			Log::Info("Depth and motion vectors: {}x{} -> {}x{} ({})", sourceVectors.x, sourceVectors.y,
				data.motionVectors.size.x, data.motionVectors.size.y,
				now == Reduce::Scaled ? "80 % of the upscaler's" : "half");
	}
	// Faster splat is XeFG's own splat for inverted depth with half the writes, so where it runs there's no padding. A sharp blend in a pass of
	// its own needs XeFG's, but for FakeMichau's by his motion map
	const bool columns = depthInverted && Plugin::offers.columnSplat && Plugin::options.columnSplat && Plugin::options.opticalCompose &&
		Plugin::options.fastWarp && !(Plugin::options.sharpBlend && Plugin::options.sharpActive == 1 && !D3D12OnVk::ColumnsReady(device.Get())) &&
		!Timing::CurrentShot().number;
	// Without a splat of XeFG's that it knows, or anything that reads its own, the tab shows it off. Motion vectors of the output's size only go
	// by this fork's composition on D3D12OnVk
	const bool sharpAlone = D3D12OnVk::SharpAlone(device.Get());
	Plugin::offers.columnSplatFits = depthInverted && (smallInputs() || (D3D12OnVk::IsDevice(device.Get()) && !(sharpAlone && Plugin::options.sharpBlend)));
	frame.padSplat = inputPasses && smallInputs() && !columns;

	if (distorted)
	{
		Barrier(cmdList, depth, InputState, XeFGInputState);
		Barrier(cmdList, mvecs, InputState, XeFGInputState);

		// The dll's own already, nothing to copy
		if (!frame.halved)
		{
			std::swap(frame.depth, frame.distortedDepth);
			std::swap(frame.mvecs, frame.distortedMvecs);
		}
	}
	else if (!frame.halved)
	{
		captured &= Capture(device.Get(), copies, depth, InputState, frame.depth, true);
		captured &= Capture(device.Get(), copies, mvecs, InputState, frame.mvecs);
	}

	if (!Hdr16())
	{
		const bool copiedHudless = Capture(device.Get(), copies, hudless, InputState, frame.hudless);
		captured &= !hudless || copiedHudless;
	}

	// Only a whole one of the back buffer's size: Cleaner UI's kernels take both at the same pixels
	frame.bareValid = frame.matchedValid = false;
	if (!wantsBare && frame.bare)
		DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(frame.bare)));
	bool takesBare = false;
	// A game may give the back buffer itself: it has the interface too, and it isn't in the state that such an image comes in
	if (bare && bare != backbuffer && !(D3D12OnVk::IsDevice(device.Get()) && D3D12OnVk::SameImage(bare, backbuffer)))
	{
		const auto region = Subrect(params, "HUDLess", bare);
		const auto whole = [&](const xefgd_resource_t& part, const D3D12_RESOURCE_DESC& desc)
			{
				return desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.SampleDesc.Count == 1 && desc.DepthOrArraySize == 1 &&
					desc.Width == settings.width && desc.Height == settings.height && !part.base.x && !part.base.y &&
					part.size.x == settings.width && part.size.y == settings.height;
			};
		takesBare = whole(region, bare->GetDesc()) && whole(data.backBuffer, backbuffer->GetDesc());
	}
	if (takesBare && !Hdr16())
	{
		// Its own format may be a typeless one, which the kernels can't read
		auto desc = bare->GetDesc();
		desc.Flags &= CopyFlags;
		desc.Format = StoredFormat(desc.Format);
		if ((frame.bareValid = Ensure(device.Get(), frame.bare, desc)))
			copies.Add(frame.bare.Get(), XeFGInputState, bare, InputState);
	}
	copies.Flush();
	if (takesBare && Hdr16())
		frame.bareValid = CaptureColor(cmdList, bare, InputState, {}, frame.bare, frame.exactHudless, false);
	if (frame.bareValid && captured)
		frame.matchedValid = MatchHudless(cmdList, frame);
	if (!frame.matchedValid && frame.matched)
		KeepForGpu(frame.matched);

	if (hudless)
		data.hudlessColor = Subrect(params, "HUDLess", hudless);

	if (Hdr16())
		captured &= CaptureColor(cmdList, hudless, InputState, data.hudlessColor.base, frame.hudless, frame.exactHudless, false) || !hudless;

	if (!captured)
		data.backBuffer = data.depth = data.motionVectors = data.hudlessColor = {};

	// The outputs are full size, XeFG writes its region at the back buffer's offset to keep letterboxing aligned
	std::ranges::fill(context->outputBases, data.backBuffer.base);

	GetViewMatrix(params, data.viewMatrix);
	GetProjectionMatrix(params, depthInverted, (float)settings.width / (float)settings.height,
		data.projectionMatrix);

	data.outputResolution[0] = (float)settings.width;
	data.outputResolution[1] = (float)settings.height;
	data.jitterOffset[0] = params.GetOr("DLSSG.JitterOffsetX", 0.0f);
	data.jitterOffset[1] = params.GetOr("DLSSG.JitterOffsetY", 0.0f);
	// Build 30: XeFG measures jitter in cells of the resized depth grid.
	if (frame.halved && sourceDepth.x && sourceDepth.y)
	{
		data.jitterOffset[0] *= float(data.depth.size.x) / float(sourceDepth.x);
		data.jitterOffset[1] *= float(data.depth.size.y) / float(sourceDepth.y);
	}

	// A cut told with a real frame that wasn't captured, while interpolation was off, would be lost. And without one the motion vectors go back
	// to a real frame that isn't here
	const bool reset = std::exchange(context->missed, false) || params.GetOr<uint32_t>("DLSSG.Reset", 0) != 0;
	data.resetHistory = reset;

	// XeFG needs both frames to have hudless or neither
	// By context: with one count for all, each of two that take turns would see every other one, and Cleaner UI would never have a pair before.
	// What it learnt doesn't go past a cut
	static std::atomic_uint64_t contexts = 0;
	if (!context->pair)
		context->pair = ++contexts << 32;
	context->pair += reset ? TunedMap::PairsRemembered + 1 : 1;
	context->pairValid = captured && previous.valid && !reset && (frame.hudless != nullptr) == (previous.hudless != nullptr);
	frame.valid = captured;
	return paired;
}

bool FrameGenerator::CompatibleOutput(const D3D12_RESOURCE_DESC& desc) const
{
	const auto& bb = context->frames[context->current].data.backBuffer;
	return desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D && desc.Format == XeFGFormat() &&
		(desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) && desc.Width == settings.width &&
		desc.Height == settings.height && desc.DepthOrArraySize == 1 && desc.MipLevels == 1 &&
		desc.SampleDesc.Count == 1 && bb.base.x == 0 && bb.base.y == 0 && bb.size.x == settings.width &&
		bb.size.y == settings.height;
}

// Whether XeFG can write the generated frame straight into the game's output instead of its own texture, saving the
// copy between them: a 2D UAV of the format XeFG writes and of the outputs' size, filled by the back buffer (with
// letterboxing the dll's outputs keep black around XeFG's region, the game's would keep a stale one).
// Direct output (the tab, DLSSG_TO_XEFG_DIRECT_OUTPUT at start): 0 off, 1 only with one generated frame per pair
// (2X), 2 also the first generated frame of a pair at 3X and up.
bool FrameGenerator::DirectOutputUsable(ID3D12Resource* output, uint32_t frameCount) const
{
	// The tab's Direct output (DLSSG_TO_XEFG_DIRECT_OUTPUT at start), changeable while the game runs: a change takes
	// effect at a pair's first frame, the only one published in ppOutputs as a direct target
	const uint32_t mode = (uint32_t)std::clamp(Plugin::options.directOutput.load(), 0, 2);

	if (mode == 0 || !output || (mode == 1 && frameCount > 1))
		return false;

	// At 3X and up on D3D12 the generated frames always go through the dll's own textures, as upstream has them. XeFG gets one array of
	// outputs for all of a pair's evaluations, and with the game's in it, nothing says whether XeFG has written it: what the game
	// had there stays on the screen where it hasn't (suspected in Wuthering Waves on an RX 9070: old images between the new ones, only at 3X and
	// up). Then each is copied, unless the dll's own composition says that it wrote it (NetworkPort::Wrote). On Vulkan the writes are followed to the image (D3D12OnVk::BeginMfgOutput)
	if (frameCount > 1 && !D3D12OnVk::IsDevice(device.Get()))
	{
		static const bool told = (Log::Info("Direct output: XeFG doesn't get the game's output at 3X and up on D3D12, each generated frame is copied to it unless the "
			"dll's own composition writes it (ACO on RDNA 3 and 4)"), true);
		(void)told;
		return false;
	}

	const auto desc = output->GetDesc();
	const auto& bb = context->frames[context->current].data.backBuffer;
	const bool usable = CompatibleOutput(desc);

	static int logged = -1;
	if (std::exchange(logged, usable ? 1 : 0) != (usable ? 1 : 0))
	{
		if (usable)
			Log::Info("Direct output: XeFG writes the generated frames into the game's output, no copy (mode {})", mode);
		else
			Log::Info("Direct output: not usable here (output format {} flags {:X} {}x{}, XeFG's format {}, back buffer "
				"{},{} {}x{}), the generated frames are copied", (uint32_t)desc.Format, (uint32_t)desc.Flags, desc.Width,
				desc.Height, (uint32_t)XeFGFormat(), bb.base.x, bb.base.y, bb.size.x, bb.size.y);
	}
	return usable;
}

FrameGenerator::InterpolateResult FrameGenerator::Interpolate(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* output,
	uint32_t frameIndex, uint32_t frameCount, float time, bool& direct)
{
	direct = false;
	if (!context || !context->pairValid)
		return InterpolateResult::Skipped;

	auto outputDesc = output->GetDesc();
	outputDesc.Format = XeFGFormat();
	outputDesc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

	const auto uploads = context->uploads.get();
	if (uploads && frameIndex == 1)
		uploads->BeginSet();

	// A test: another time in every pair gives the XMX networks new constants in every pair
	if (uploads && Plugin::options.xmxTimeTest && XeFG::SupportsTime())
		time = uploads->Sets() % 2 ? 0.45f : 0.55f;

	// Where the pair's first frame goes straight into the game's output, there's no use for a texture of ours for it
	if (frameIndex == 1)
		direct = DirectOutputUsable(output, frameCount);
	for (uint32_t i = 0; i < frameCount; i++)
	{
		if (!i && (direct || (frameIndex > 1 && context->outputPtrs[0])))
			continue;

		if (!context->outputs[i])
			context->outputs[i] = CreateTexture(device.Get(), outputDesc, OutputState, L"dlssg-to-xefg output");

		if (!context->outputs[i])
			return InterpolateResult::Failed;
	}

	auto fill = [this](const Frame& frame, xefgd_frame_t& out)
		{
			out = frame.data;
			out.backBuffer.pResource = frame.backbuffer.Get();
			out.depth.pResource = frame.depth.Get();
			out.motionVectors.pResource = frame.mvecs.Get();
			out.hudlessColor.pResource = frame.hudless.Get();
		};

	xefgd_exec_params_t params{};
	fill(context->frames[context->previous], params.prev);
	fill(context->frames[context->current], params.next);

	// Cleaner UI: the two real frames without interface, or neither
	ID3D12Resource* bare[2]{};
	bool waitsBare = false;
	if (const auto &older = context->frames[context->previous], &newer = context->frames[context->current];
		older.bareValid && newer.bareValid && older.matchedValid == newer.matchedValid)
	{
		const bool matched = newer.matchedValid;
		bare[0] = (matched ? older.matched : older.bare).Get(), bare[1] = (matched ? newer.matched : newer.bare).Get(), context->bareWaits = 0;
		// From here on Cleaner UI's look at it is about this one (BareWatch), until it refuses it
		auto asked = Plugin::HudlessColors::Asked, own = Plugin::HudlessColors::Own;
		if (matched && !Plugin::hudlessColors.compare_exchange_strong(asked, Plugin::HudlessColors::Matched))
			Plugin::hudlessColors.compare_exchange_strong(own, Plugin::HudlessColors::Matched);
	}
	else if (older.bareValid || newer.bareValid)
	{
		// Only one: it was turned on just now, or the game left a frame out. Nothing is cleaned for a pair or two, which finding the interface
		// from nothing hardly would, and its images aren't created for that. A game that only gives it now and then goes without
		if (std::exchange(context->bareWaitPair, context->pair) != context->pair)
			++context->bareWaits;
		waitsBare = context->bareWaits <= 2;
	}
	const uint64_t cleanPair = Plugin::options.cleanUi && !waitsBare ? context->pair : 0;

	// Publish the entire list exactly once. Later calls never replace a pointer, even if
	// the game changes the destination or toggles an option (builds 7, 10 and 11).
	// Keep upstream's initialization of empty slots for non-optimized calls.
	for (uint32_t i = 0; i < MaxFrames; ++i)
		if (frameIndex == 1 || (!context->mfgCopies && !context->outputPtrs[i]))
			context->outputPtrs[i] = context->outputs[i].Get();
	if (frameIndex == 1)
	{
		// A wrapped one would be gone with its evaluation, and the pair's others still give it to XeFG
		context->firstOutput = direct && frameCount > 1 ? output : nullptr;
		if (direct)
			context->outputPtrs[0] = output;
	}
	params.ppOutputs = context->outputPtrs;
	params.pOutputBases = context->outputBases;
	params.numInterpolatedFrames = (uint8_t)frameCount;
	params.uiCompositionEnabled = settings.uiMode != XEFGD_UI_MODE_AUTO;

	// Frame 1 runs the per pair work and generates its frame, the rest only generate theirs
	params.firstFrameIndex = frameIndex - 1;
	params.frameCount = 1;

	// The network port records its own kernels for the parts of XeFG's network it has, and scales the flows of the
	// default network to a chosen time
	const auto& model = XeFGModels::Get(settings.model);
	// The network's flow nets are CM kernels, or for development pass for ones
	// The time test is about the constants XeFG's own times take, which scaled flows would leave out
	const bool cmFlows = Plugin::options.cmFlows && XeFG::SupportsTime() && model.scaledFlows &&
		(model.cm || NetworkPort::CmFlowsOnHlsl()) && !(uploads && Plugin::options.xmxTimeTest);
	const bool scaleFlows = model.scaledFlows && (!model.cm || cmFlows);

	// XeFG's own times above 4X (fifths and sixths) are as much outside what its flow nets place well as a chosen one,
	// computed the way XeFG does. At 3X and 4X the tab's switch decides: XeFG's own times, or 0.5 as well. Wherever the
	// nets run at 0.5 the generated frames of a pair share them
	constexpr uint32_t XeFGOwnFrames = 3;
	const bool ownTimes = time <= 0.0f && frameCount <= XeFGOwnFrames;
	const bool middle = !ownTimes || (frameCount > 1 && Plugin::options.shareFlows);
	const float frameTime = time > 0.0f ? time : (float)frameIndex * (1.0f / (float)(frameCount + 1));
	const float flowTime = middle ? frameTime : 0.0f;

	const bool skipWaits = Plugin::options.skipWaits && D3D12OnVk::IsDevice(device.Get());
	if (skipWaits)
		D3D12OnVk::SkipWaits(cmdList, true);
	const bool motionGrid = D3D12OnVk::IsDevice(device.Get());
	if (motionGrid)
	{
		const auto grid = context->frames[context->current].data.motionVectors.size;
		D3D12OnVk::MotionGrid(cmdList, grid.x, grid.y, Plugin::options.columnSplat);
		D3D12OnVk::CleanUi(cmdList, cleanPair, bare[0], bare[1]);
	}

	// At 2X the only frame is the middle one, as XeFG runs it
	if (cmFlows && (frameCount > 1 || frameTime != 0.5f))
	{
		// At 0.5 whatever the switch says, which then only decides whether they're shared: XeFG writes the constant
		// buffers these nets have their time in on the command list, whenever it changes. So it doesn't, not even with
		// the count
		if (const float netTime = NetworkPort::BeginCm(cmdList, frameTime,
			{ frameCount > 1 && middle ? context.get() : nullptr, frameIndex == 1 },
			context->frames[context->current].padSplat);
			netTime > 0.0f)
			time = netTime;
	}
	else
	{
		// What the reuses keep is the port's, which all the generators record with
		static std::atomic<const Context*> last = nullptr;
		if (last.exchange(context.get()) != context.get())
			NetworkPort::ResetReuse();

		// At 3X and up, where XeFG never gets the game's output (DirectOutputUsable)
		ID3D12Resource* const target = frameCount > 1 && !direct && Plugin::options.directOutput >= 2 && !D3D12OnVk::IsDevice(device.Get()) &&
			CompatibleOutput(output->GetDesc()) ? output : nullptr;
		// Not while a shot is recorded: it has to have XeFG's composition, which the sharper pass runs instead of
		NetworkPort::Begin(cmdList, settings.waveMatrix,
			scaleFlows ? flowTime : 0.0f, { scaleFlows && frameCount > 1 ? context.get() : nullptr, frameIndex == 1, frameIndex - 1, frameCount },
			context->frames[context->current].padSplat, model.sharpBlend && Plugin::options.sharpBlend && !Timing::CurrentShot().number,
			{ settings.ownPasses && Plugin::options.opticalCompose && Plugin::options.fastWarp && !Timing::CurrentShot().number,
				cleanPair, { bare[0], bare[1] }, Plugin::options.cleanUi && settings.uiMode == XEFGD_UI_MODE_AUTO, target },
			settings.model == XeFGModels::Hlsl);
	}

	// Bind only the current position and only for this Execute. OptiScaler need not
	// expose future destinations. Success alone doesn't prove the target was written.
	const bool route = context->mfgCopies && frameIndex > 1 && D3D12OnVk::IsDevice(device.Get()) &&
		CompatibleOutput(output->GetDesc());
	if (route)
		D3D12OnVk::BeginMfgOutput(cmdList, context->outputPtrs[frameIndex - 1], output);
	const auto result = [&]
		{
			const XmxUploads::Scope scope(uploads, cmdList);
			return XeFG::Execute(context->handle, cmdList, params, time);
		}();
	if (route)
		direct = D3D12OnVk::EndMfgOutput(cmdList);
	NetworkPort::End();
	direct |= NetworkPort::Wrote();
	if (motionGrid)
	{
		D3D12OnVk::MotionGrid(cmdList, 0, 0, false);
		D3D12OnVk::CleanUi(cmdList, 0);
	}
	if (skipWaits)
		D3D12OnVk::SkipWaits(cmdList, false);

	if (uploads && frameIndex == frameCount)
		uploads->EndSet(frameCount);

	if (result == XEFGD_RESULT_SUCCESS)
		return InterpolateResult::Interpolated;

	if (result > 0)
	{
		// Warnings, like prev and next areas differing after a dynamic resolution change
		Log::Debug("XeFG Execute warning: {}, frame {}/{}", result, frameIndex, frameCount);
		return InterpolateResult::Skipped;
	}

	Log::Error("XeFG Execute error: {}, frame {}/{}", result, frameIndex, frameCount);
	context->pairValid = false;
	return InterpolateResult::Failed;
}

void FrameGenerator::Retire(std::shared_ptr<FrameGenerator> generator)
{
	if (generator)
	{
		auto done = generator->progress->Reached(false);
		DeferredDestroy::Add(std::move(generator), std::move(done));
	}
}

NGXResult FrameGenerator::Evaluate(ID3D12GraphicsCommandList* cmdList, const NGXParameter& params,
	ID3D12GraphicsCommandList* captureList, bool cooperative)
{
	auto backbuffer = params.GetOr<ID3D12Resource*>("DLSSG.Backbuffer", nullptr);
	auto output = params.GetOr<ID3D12Resource*>("DLSSG.OutputInterpolated", nullptr);
	auto outputReal = params.GetOr<ID3D12Resource*>("DLSSG.OutputReal", nullptr);

	// FrameInterpolation.InterpolationTime in (0, 1) places the generated frame instead of
	// MultiFrameIndex / (MultiFrameCount + 1), like DLSS Enabler. 0 or nothing is the default without a word
	float time = params.GetOr("FrameInterpolation.InterpolationTime", 0.0f);
	static bool loggedTime = false;
	static bool loggedOutside = false;

	if (time > 0.0f && time < 1.0f && XeFG::SupportsTime())
	{
		if (!std::exchange(loggedTime, true))
			Log::Info("FrameInterpolation.InterpolationTime override active (first value {})", time);
	}
	else
	{
		if (time != 0.0f && !std::exchange(loggedOutside, true))
		{
			Log::Warn("FrameInterpolation.InterpolationTime = {} {}, using the default MultiFrameIndex / "
				"(MultiFrameCount + 1)", time, XeFG::SupportsTime() ? "is outside (0;1)" : "isn't supported");
		}

		time = 0.0f;
	}

	// The set's later evaluations go by what its first one decided, whichever way that ended
	const bool first = params.GetOr<uint32_t>("DLSSG.MultiFrameIndex", 1) <= 1;
	if (first)
	{
		copiesOnly = false;
		notCaptured = "the back buffer or the output is missing";
	}

	const auto interruptPair = [this]()
	{
		if (context)
		{
			context->pairValid = false;
			NetworkPort::ResetReuse();
		}
	};
	if (!backbuffer || !output)
	{
		if (context && context->mfgCopies)
			interruptPair();
		if (context)
			context->missed |= first;
		Log::Error("Missing backbuffer or output");
		return NGX_FAIL_INVALID_PARAMETER;
	}

	Diagnostics::DeviceRemoved(device.Get());

	if (first)
	{
		Timing::RealFrame();
		Plugin::LogOptions(params.GetOr<uint32_t>("DLSSG.MultiFrameCount", 1));
	}

	// What reads the game's resources at a set's first evaluation goes to the capture list where there is one. It runs
	// right before cmdList with the resources in the same states, so anything recorded there could be in cmdList too.
	// It may hold the caller's own commands already, with any state set: what's recorded there sets all it uses, like
	// it does in cmdList
	ID3D12GraphicsCommandList* const captureTo = first && captureList ? captureList : cmdList;

	// After everything recorded into cmdList, whichever way out: what this evaluation retires may go once the GPU got there
	struct Progressed
	{
		FrameGenerator& generator;
		ID3D12GraphicsCommandList* list;
		~Progressed()
		{
			DeferredDestroy::currentDone = nullptr;
			DeferredDestroy::currentKnown = false;
			generator.progress->Record(generator.device.Get(), list);
		}
	} progressed{ *this, cmdList };
	DeferredDestroy::currentDone = progress->Reached(true);
	DeferredDestroy::currentKnown = progress->Known();

	// Everything recorded from here on, whichever way out
	struct Timed
	{
		GpuTimer& timer;
		ID3D12GraphicsCommandList* list;
		~Timed() { Spans::End("progress bar, other"); timer.End(list); }
	} timed{ timer, cmdList };

	// Not from the capture list, which may run on another queue, a while before cmdList: its copies aren't counted
	timer.Begin(device.Get(), cmdList);
	Spans::Begin(device.Get(), cmdList);

	// While the network port's kernels are being created: a bar in the real and the generated frames, only where the
	// game gets both, else it would blink with every other frame. Never in the back buffer
	const auto progress = NetworkPort::Progress();

	// Where the real frame is read from: the game's back buffer, or for a cooperative caller once the set's first
	// evaluation copied it, the dll's copy. The same bits (a CopyResource, at most into the UNORM twin of an sRGB
	// format, which copies take as the same format; of 16-bit HDR the exact copy, not XeFG's), and the game may be
	// writing its own already
	const auto realSource = [&]() -> std::pair<ID3D12Resource*, D3D12_RESOURCE_STATES>
		{
			if (copiesOnly)
			{
				const auto& frame = context->frames[context->current];
				return { Hdr16() ? frame.exactBackbuffer.Get() : frame.backbuffer.Get(), XeFGInputState };
			}

			return { backbuffer, BackbufferState };
		};

	// 1-based positions. A cooperative caller may release the game immediately after capture.
	const uint32_t frameCount = std::clamp(params.GetOr<uint32_t>("DLSSG.MultiFrameCount", 1), 1u, MaxFrames);
	const uint32_t frameIndex = std::clamp(params.GetOr<uint32_t>("DLSSG.MultiFrameIndex", 1), 1u, frameCount);
	LogOutputs(output, outputReal, frameIndex, frameCount);
	const bool interpolation = params.GetOr<uint32_t>("DLSSG.EnableInterp", 1) != 0;
	const bool inputs = interpolation && params.GetOr<ID3D12Resource*>("DLSSG.Depth", nullptr) &&
		params.GetOr<ID3D12Resource*>("DLSSG.MVecs", nullptr);
	const bool capture = frameIndex == 1 && (first || !copiesOnly);
	const bool separate = captureTo != cmdList;
	// On D3D12 it only saved barriers, and there the captures are upstream's at every multiplier
	const bool batch = inputs && capture && frameCount > 1 && Plugin::options.mfgCopies && D3D12OnVk::IsDevice(device.Get());

	const auto writeReal = [&]()
		{
			const auto [source, sourceState] = realSource();
			Copy(cmdList, outputReal, OutputState, source, sourceState);
			DrawProgressBar(cmdList, outputReal, progress.done, progress.total);
			static constexpr const char* RealAt[] = { "real output at 1", "real output at 2", "real output at 3",
				"real output at 4", "real output at 5" };
			Spans::Mark(frameIndex > 1 && context && context->mfgCopies ?
				RealAt[frameIndex - 1] : "copy of the real frame to its output");
		};

	// TunedCopyReal may combine both writes only on the evaluation list. On a separate list, capture
	// just the inputs, then copy the real output from our history once the game can resume.
	const bool realAfterCapture = outputReal && separate && inputs;
	if (outputReal && !batch && !realAfterCapture)
		writeReal();

	if (!interpolation)
	{
		if (context)
		{
			context->pairValid = false;
			context->missed |= first;
		}
		NetworkPort::ResetReuse();

		if (first)
			notCaptured = "interpolation is off (DLSSG.EnableInterp 0)";

		return NGX_SUCCESS;
	}

	if (!inputs)
	{
		if (context && context->mfgCopies)
			interruptPair();
		if (context)
			context->missed |= first;
		if (first)
			notCaptured = "depth or motion vectors are missing";

		Log::Error("Missing depth or motion vectors");
		return NGX_FAIL_INVALID_PARAMETER;
	}

	if (capture)
	{
		{
			const XMFLOAT3 forward = GetVector(params, "CameraFwd"), right = GetVector(params, "CameraRight");
			const float f[3] = { forward.x, forward.y, forward.z }, r[3] = { right.x, right.y, right.z };
			NetworkPort::Camera(f, r);
		}
		const bool paired = CaptureRealFrame(captureTo, params, frameCount, separate, cooperative, batch,
			batch && !separate ? outputReal : nullptr);
		if (context)
		{
			context->publishedCount = frameCount;
			context->mfgCopies = batch;
			context->nextIndex = 1;
		}

		// D3D12OnVk: the game's images the capture borrowed go back to vkd3d-proton's layouts at the end of the capture
		// list, so that nothing after it touches them, before anything is recorded into cmdList
		if (separate && D3D12OnVk::IsDevice(device.Get()))
			D3D12OnVk::RestoreLayouts(captureTo);

		// From here on, and in the set's later evaluations, XeFG reads only the copies, and the back buffer is read
		// from the dll's copy where there is one. Without a context (a failed creation) or with a failed copy, the back
		// buffer itself is shown, read where it's needed as always
		const bool copied = context && context->frames[context->current].valid;
		copiesOnly = cooperative && copied;
		notCaptured = copied ? nullptr
			: context ? "a copy of the game's resources failed" : "XeFG has no context";

		if (!separate)
		{
			if (batch && outputReal)
				DrawProgressBar(cmdList, outputReal, progress.done, progress.total);
			Spans::Mark(paired ? "MFG capture + real output (single read)" :
				batch && outputReal ? "MFG capture + real output (grouped transfers)" :
				"capture of the real frame (back buffer, depth, motion vectors, hudless copies)");
		}

		if (!context || !context->pairValid)
			NetworkPort::ResetReuse();

		// Only vkd3d-proton's own devices have this interface
		Microsoft::WRL::ComPtr<ID3D12DXVKInteropDevice> interop;
		const auto vkd3d = D3D12OnVk::IsDevice(device.Get()) ? D3D12OnVk::OnVkd3d(device.Get()) ? Plugin::Vkd3d::Vulkan : Plugin::Vkd3d::None
			: SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(&interop))) ? Plugin::Vkd3d::D3D12 : Plugin::Vkd3d::None;
		Plugin::Report({ settings.width, settings.height, frameCount,
			settings.uiMode != XEFGD_UI_MODE_AUTO, settings.model, settings.waveMatrix, context == nullptr, Hdr16(), vkd3d });

		if (realAfterCapture)
			writeReal();
	}

	// A missing, repeated or out-of-order position cannot borrow old outputs. Wait for
	// index 1 to publish a fresh list after a cut, multiplier change or interrupted pair.
	if (context && context->pairValid && frameIndex > 1 && (context->mfgCopies || Plugin::options.mfgCopies) &&
		(context->publishedCount != frameCount || (context->mfgCopies && context->nextIndex != frameIndex) ||
			params.GetOr<uint32_t>("DLSSG.Reset", 0)))
		interruptPair();

	// Debug's "Measure and save frames": a shot starts with every reused part run in full
	const auto shot = Timing::CurrentShot();
	if (shot.number && !shot.frame && frameIndex == 1)
		NetworkPort::ResetReuse();
	D3D12OnVk::Capture(shot, frameIndex - 1, frameCount, Timing::MeasureFolder());

	bool direct = false;
	const auto result = Interpolate(cmdList, output, frameIndex, frameCount, time, direct);
	if (context && context->mfgCopies)
	{
		if (result == InterpolateResult::Interpolated)
			++context->nextIndex;
		else if (context->pairValid || result == InterpolateResult::Failed)
			interruptPair();
	}
	Spans::Mark("XeFG's evaluation (with the per dispatch profile's own cost)");

	// Without a usable pair (first frame, reset) the real frame is shown again, that's not an error. Written directly,
	// the generated frame needs no copy, only its writes finished before what reads the output
	if (result == InterpolateResult::Interpolated && direct)
	{
		D3D12_RESOURCE_BARRIER barrier{ D3D12_RESOURCE_BARRIER_TYPE_UAV };
		barrier.UAV.pResource = output;
		cmdList->ResourceBarrier(1, &barrier);
	}
	else
	{
		const auto [source, sourceState] = realSource();
		if (result != InterpolateResult::Interpolated ||
			!WriteOutput(cmdList, output, context->outputs[frameIndex - 1].Get(), source, sourceState))
			Copy(cmdList, output, OutputState, source, sourceState);
	}
	Spans::Mark(direct && frameIndex > 1 && result == InterpolateResult::Interpolated ?
		"MFG later output (direct, UAV barrier)" : "copy of the generated frame to the output");

	if (outputReal)
		DrawProgressBar(cmdList, output, progress.done, progress.total);

	return result == InterpolateResult::Failed ? NGX_FAIL : NGX_SUCCESS;
}
