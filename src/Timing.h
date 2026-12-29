// GPU time of the dll's evaluations per real frame, for the OptiScaler tab
#pragma once

#include "D3D12OnVk.h"

#include <d3d12.h>
#include <wrl/client.h>

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>

namespace Timing
{
	// Someone reads the times: the tab was drawn a moment ago, or the log has them (LogChange)
	bool Wanted();
	void TabDrawn();
	void Watch(uint32_t ms); // the log has them for that long from now

	// A real frame's first evaluation is about to be recorded
	void RealFrame();
	uint64_t CurrentFrame();

	// GPU time of one evaluation of real frame
	void Add(uint64_t frame, float ms);

	// The average over the last real frames, generated 0 while there is none yet
	struct Times
	{
		float perGenerated = 0.0f;
		float perReal = 0.0f;
		uint32_t generated = 0; // frames between two real frames
	};

	Times Get();
	void ResetWindow(); // exclude queued samples after switching implementations

	// Debug's "Measure and save frames" (TunedMeasure.inl)
	void StartMeasure();
	void StopMeasure();

	struct Measure
	{
		bool running = false, done = false; // done: one ended since the dll was loaded
		uint32_t percent = 0;
	};

	Measure MeasureState();

	// What the frame capture saves of the current real frame, and where
	D3D12OnVk::Shot CurrentShot();
	const std::filesystem::path& MeasureFolder();
} // namespace Timing

// Times what is recorded into the game's command list between Begin and End with timestamp queries, and hands the
// result to Timing some evaluations later, when the GPU is surely done with it
class GpuTimer
{
public:
	void Begin(ID3D12Device* device, ID3D12GraphicsCommandList* list);
	void End(ID3D12GraphicsCommandList* list);

	// A separate timer instance can measure a group of passes without adding to the frame total.
	struct Sample { uint64_t tag = 0; float ms = 0; };
	bool BeginInterval(ID3D12Device* device, ID3D12GraphicsCommandList* list, uint64_t tag, Sample& previous);

private:
	// Evaluations between recording one and reading its timestamps, as DeferredDestroy waits
	static constexpr uint32_t Slots = 32;

	struct Slot
	{
		uint64_t frame = 0, lastBegin = 0;
		bool pending = false;
	};

	bool Create(ID3D12Device* device);

	Microsoft::WRL::ComPtr<ID3D12QueryHeap> heap;
	Microsoft::WRL::ComPtr<ID3D12Resource> readback;
	uint64_t frequency = 0;
	Slot slots[Slots];
	uint32_t next = 0;
	bool open = false;
	bool failed = false;
};

// How far the GPU is through the lists of the evaluations: each ends with a write of its number to a buffer the CPU reads.
// For objects that may only go once the GPU is done with them, the dll isn't told the queue its lists run on
class GpuProgress : public std::enable_shared_from_this<GpuProgress>
{
public:
	// At the end of an evaluation's list. Records nothing where the list can't do the write
	void Record(ID3D12Device* device, ID3D12GraphicsCommandList* list);

	// Says whether the GPU is through all evaluations so far, or through the one being recorded too (current). Also true
	// where nothing is recorded and once the device is gone
	std::function<bool()> Reached(bool current);

	// Whether that is known at all: the GPU's writes can be read
	bool Known() const { return finished.load() != nullptr; }

private:
	bool Passed(uint32_t evaluation) const;

	Microsoft::WRL::ComPtr<ID3D12Device> device;
	Microsoft::WRL::ComPtr<ID3D12Resource> readback;
	std::atomic<const volatile uint32_t*> finished = nullptr;
	std::atomic<uint32_t> recorded = 0;
	bool failed = false;
};
