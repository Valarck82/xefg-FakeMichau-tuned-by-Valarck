#include "Timing.h"
#include "Log.h"
#include "NetworkPort.h"
#include "Plugin.h"
#include "Util.h"

#include <Windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <deque>
#include <format>
#include <mutex>
#include <string>
#include <utility>

namespace
{
	// Real frames the tab's line covers
	constexpr size_t Window = 60;
	constexpr ULONGLONG TabIdleMs = 2000;

	std::mutex mutex;
	std::atomic<ULONGLONG> tabDrawnAt = 0, watchedUntil = 0;
	uint64_t currentFrame = 0, firstFrame = 0;

	// The real frame whose evaluations are coming in
	uint64_t openFrame = 0;
	float openMs = 0.0f;
	uint32_t openEvaluations = 0;

	// Of each real frame: its evaluations, and the GPU ms of all of them
	struct Real
	{
		float ms;
		uint32_t evaluations;
	};

	std::deque<Real> window;
	bool logRadvWindow = true;

	Timing::Times Average()
	{
		if (window.empty())
			return {};

		// The real frames of a window may not have the same number of generated ones: another multiplier, or a game that picks them as it goes
		float ms = 0.0f;
		uint32_t evaluations = 0;
		for (const auto& real : window)
			ms += real.ms, evaluations += real.evaluations;
		return { ms / float(evaluations), ms / float(window.size()), window.back().evaluations };
	}

#include "TunedMeasure.inl"

	// In the log when it changes, where the driver may make the same shaders faster while they run (FrameGenerator.cpp)
	void LogChange()
	{
		constexpr float Change = 0.1f; // of what it was
		constexpr ULONGLONG IntervalMs = 3000;
		constexpr uint32_t Lines = 60;
		static float logged = 0.0f;
		static ULONGLONG at = 0;
		static uint32_t lines = 0;

		if (GetTickCount64() >= watchedUntil || measure.running || window.size() < Window || lines == Lines || GetTickCount64() - at < IntervalMs)
			return;
		const float now = Average().perGenerated;
		if (std::abs(now - logged) < Change * logged)
			return;
		Log::Info("GPU time: {:.2f} ms per fake frame{}", now, logged ? std::format(", it was {:.2f}", logged) : "");
		logged = now;
		at = GetTickCount64();
		lines++;
	}
} // namespace

bool Timing::Wanted()
{
	const ULONGLONG now = GetTickCount64();
	return measure.running || now - tabDrawnAt < TabIdleMs || now < watchedUntil;
}

void Timing::TabDrawn() { tabDrawnAt = GetTickCount64(); }

void Timing::Watch(uint32_t ms) { watchedUntil = GetTickCount64() + ms; }

void Timing::RealFrame()
{
	std::scoped_lock lock(mutex);
	currentFrame++;
	measure.Step(currentFrame);
}

uint64_t Timing::CurrentFrame()
{
	std::scoped_lock lock(mutex);
	return currentFrame;
}

void Timing::ResetWindow()
{
	std::scoped_lock lock(mutex);
	window.clear();
	logRadvWindow = true;
	firstFrame = currentFrame + 1;
	openMs = 0.0f;
	openEvaluations = 0;
}

void Timing::Add(uint64_t frame, float ms)
{
	std::scoped_lock lock(mutex);
	measure.Add(frame, ms);
	if (frame < firstFrame)
		return;
	if (openEvaluations && frame != openFrame)
	{
		// All evaluations of the open real frame are in
		window.push_back({ openMs, openEvaluations });
		if (window.size() > Window)
			window.pop_front();
		// A single tab average after a switch or choice, even for small differences.
		// This reuses the menu's samples and adds no timestamp queries.
		if (logRadvWindow && window.size() == Window && Plugin::offers.acoRdna2 && !measure.running &&
			!Plugin::options.profile && std::all_of(window.begin(), window.end(),
				[](const Real& r) { return r.evaluations == window.back().evaluations; }))
		{
			logRadvWindow = false;
			const auto t = Average();
			Log::Info("RADV timing: {}x, {} real frames, {:.4f} ms per real frame, {:.4f} ms per fake frame",
				t.generated + 1, Window, t.perReal, t.perGenerated);
		}
		LogChange();
		openMs = 0.0f;
		openEvaluations = 0;
	}

	openFrame = frame;
	openMs += ms;
	openEvaluations++;
}

Timing::Times Timing::Get()
{
	std::scoped_lock lock(mutex);
	return Average();
}

void Timing::StartMeasure() { measure.start = true; }

void Timing::StopMeasure()
{
	// One that waits for frame generation to be on doesn't go through Step
	if (!measure.running)
		measure.start = false;
	else
		measure.stop = true;
}

Timing::Measure Timing::MeasureState()
{
	return { measure.running || measure.start, measure.done, measure.percent };
}

D3D12OnVk::Shot Timing::CurrentShot()
{
	std::scoped_lock lock(mutex);
	return measure.shot;
}

const std::filesystem::path& Timing::MeasureFolder()
{
	static const auto folder = ThisModulePath().parent_path() / L"xefg_data";
	return folder;
}

bool GpuTimer::Create(ID3D12Device* device)
{
	// Any direct queue of the device has the frequency of the one the game's list runs on
	Microsoft::WRL::ComPtr<ID3D12CommandQueue> queue;
	const D3D12_COMMAND_QUEUE_DESC queueDesc{ D3D12_COMMAND_LIST_TYPE_DIRECT };
	const D3D12_QUERY_HEAP_DESC heapDesc{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Slots * 2 };
	const D3D12_HEAP_PROPERTIES heapProperties{ D3D12_HEAP_TYPE_READBACK };
	const D3D12_RESOURCE_DESC bufferDesc{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, Slots * 2 * sizeof(uint64_t), 1, 1, 1,
		DXGI_FORMAT_UNKNOWN, { 1, 0 }, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };

	if (FAILED(device->CreateCommandQueue(&queueDesc, IID_PPV_ARGS(&queue))) ||
		FAILED(queue->GetTimestampFrequency(&frequency)) || !frequency ||
		FAILED(device->CreateQueryHeap(&heapDesc, IID_PPV_ARGS(&heap))) ||
		FAILED(device->CreateCommittedResource(&heapProperties, D3D12_HEAP_FLAG_NONE, &bufferDesc,
			D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&readback))))
	{
		Log::Warn("Timing: no timestamp queries on this device, GPU times aren't measured");
		heap.Reset();
		return false;
	}

	return true;
}

void GpuTimer::Begin(ID3D12Device* device, ID3D12GraphicsCommandList* list)
{
	Sample previous;
	if (!failed && Timing::Wanted() && BeginInterval(device, list, Timing::CurrentFrame(), previous) && previous.ms > 0.0f)
		Timing::Add(previous.tag, previous.ms);
}

bool GpuTimer::BeginInterval(ID3D12Device* device, ID3D12GraphicsCommandList* list, uint64_t tag, Sample& previous)
{
	previous = {};
	if (failed || (!heap && !Create(device)))
	{
		failed = true;
		return false;
	}

	// The slot's last use is Slots evaluations old
	if (auto& slot = slots[next]; slot.pending)
	{
		slot.pending = false;
		previous.tag = slot.frame;
		const D3D12_RANGE range{ next * 2 * sizeof(uint64_t), (next + 1) * 2 * sizeof(uint64_t) };
		uint64_t* ticks = nullptr;
		if (SUCCEEDED(readback->Map(0, &range, reinterpret_cast<void**>(&ticks))))
		{
			const uint64_t begin = ticks[next * 2], end = ticks[next * 2 + 1];
			const D3D12_RANGE nothing{};
			readback->Unmap(0, &nothing);

			// A list that was never executed leaves what was there before
			const float ms = float(double(end - begin) * 1000.0 / double(frequency));
			if (begin && begin != slot.lastBegin && end > begin && ms < 1000.0f)
				previous.ms = ms;
			slot.lastBegin = begin;
		}
	}

	list->EndQuery(heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, next * 2);
	slots[next].frame = tag;
	open = true;
	return true;
}

void GpuTimer::End(ID3D12GraphicsCommandList* list)
{
	if (!open)
		return;

	open = false;
	list->EndQuery(heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, next * 2 + 1);
	list->ResolveQueryData(heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, next * 2, 2, readback.Get(), next * 2 * sizeof(uint64_t));
	slots[next].pending = true;
	next = (next + 1) % Slots;
}

void GpuProgress::Record(ID3D12Device* recordingDevice, ID3D12GraphicsCommandList* list)
{
	Microsoft::WRL::ComPtr<ID3D12GraphicsCommandList2> list2;
	if (failed || FAILED(list->QueryInterface(IID_PPV_ARGS(&list2))))
		return;

	if (!finished)
	{
		failed = true;

		const D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_READBACK };
		const D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, sizeof(uint32_t), 1, 1, 1,
			DXGI_FORMAT_UNKNOWN, { 1, 0 }, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
		D3D12_FEATURE_DATA_D3D12_OPTIONS3 options{};
		void* mapped = nullptr;

		if (FAILED(recordingDevice->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS3, &options, sizeof(options))) ||
			!(options.WriteBufferImmediateSupportFlags & (1 << list->GetType())) ||
			FAILED(recordingDevice->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
				D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&readback))) ||
			FAILED(readback->Map(0, nullptr, &mapped)))
		{
			Log::Info("The GPU's progress can't be read back, what it may still use is kept for a number of evaluations");
			return;
		}

		device = recordingDevice;
		failed = false;
		finished = static_cast<const volatile uint32_t*>(mapped);
	}

	// Out: once all work before it is done
	const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER write{ readback->GetGPUVirtualAddress(), ++recorded };
	const auto mode = D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT;
	list2->WriteBufferImmediate(1, &write, &mode);
}

bool GpuProgress::Passed(uint32_t evaluation) const
{
	const auto value = finished.load();
	return !value || int32_t(*value - evaluation) >= 0 || device->GetDeviceRemovedReason() != S_OK;
}

std::function<bool()> GpuProgress::Reached(bool current)
{
	return [self = shared_from_this(), evaluation = recorded + (current ? 1 : 0)] { return self->Passed(evaluation); };
}
