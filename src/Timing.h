// GPU time of the dll's evaluations per real frame, for the OptiScaler tab
#pragma once

#include "D3D12OnVk.h"

#include <d3d12.h>
#include <wrl/client.h>

#include <cstdint>
#include <filesystem>

namespace Timing
{
	// Someone reads the times: the tab was drawn a moment ago
	bool Wanted();
	void TabDrawn();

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

private:
	// Evaluations between recording one and reading its timestamps, as DeferredDestroy waits
	static constexpr uint32_t Slots = 32;

	struct Slot
	{
		uint64_t frame = 0;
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
