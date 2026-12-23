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
#include <numeric>
#include <string>
#include <utility>

namespace
{
	// Real frames the tab's line covers
	constexpr size_t Window = 60;
	constexpr ULONGLONG TabIdleMs = 2000;

	std::mutex mutex;
	std::atomic<ULONGLONG> tabDrawnAt = 0;
	uint64_t currentFrame = 0;

	// The real frame whose evaluations are coming in
	uint64_t openFrame = 0;
	float openMs = 0.0f;
	uint32_t openEvaluations = 0;

	std::deque<float> window; // GPU ms per real frame
	uint32_t generated = 0;   // evaluations of the real frame that came in last

#include "TunedMeasure.inl"
} // namespace

bool Timing::Wanted() { return measure.running || GetTickCount64() - tabDrawnAt < TabIdleMs; }

void Timing::TabDrawn() { tabDrawnAt = GetTickCount64(); }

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

void Timing::Add(uint64_t frame, float ms)
{
	std::scoped_lock lock(mutex);
	measure.Add(frame, ms);
	if (openEvaluations && frame != openFrame)
	{
		// All evaluations of the open real frame are in
		window.push_back(openMs);
		if (window.size() > Window)
			window.pop_front();
		generated = openEvaluations;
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
	if (window.empty() || !generated)
		return {};

	const float perReal = std::accumulate(window.begin(), window.end(), 0.0f) / float(window.size());
	return { perReal / float(generated), perReal, generated };
}

void Timing::StartMeasure() { measure.start = true; }

void Timing::StopMeasure() { measure.stop = true; }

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
	if (failed || !Timing::Wanted())
		return;

	if (!heap && !Create(device))
	{
		failed = true;
		return;
	}

	// The slot's last use is Slots evaluations old
	if (auto& slot = slots[next]; slot.pending)
	{
		slot.pending = false;
		const D3D12_RANGE range{ next * 2 * sizeof(uint64_t), (next + 1) * 2 * sizeof(uint64_t) };
		uint64_t* ticks = nullptr;
		if (SUCCEEDED(readback->Map(0, &range, reinterpret_cast<void**>(&ticks))))
		{
			const uint64_t begin = ticks[next * 2], end = ticks[next * 2 + 1];
			const D3D12_RANGE nothing{};
			readback->Unmap(0, &nothing);

			// A list that was never executed leaves what was there before
			const float ms = float(double(end - begin) * 1000.0 / double(frequency));
			if (begin && end > begin && ms < 1000.0f)
				Timing::Add(slot.frame, ms);
		}
	}

	list->EndQuery(heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, next * 2);
	slots[next].frame = Timing::CurrentFrame();
	open = true;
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
