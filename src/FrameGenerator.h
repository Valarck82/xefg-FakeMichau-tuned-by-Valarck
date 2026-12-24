#pragma once

#include "NGX.h"
#include "Timing.h"
#include "WaveMatrix.h"
#include "XeFG.h"

#include <wrl/client.h>

#include <memory>

using Microsoft::WRL::ComPtr;

// One DLSSG feature instance, driving one XeFG context
class FrameGenerator
{
public:
	// 6x
	static constexpr uint32_t MaxFrames = 5;

	explicit FrameGenerator(ID3D12Device* device) : device(device) {}

	// Called once per generated frame, DLSSG.MultiFrameIndex 1 starts a new real frame.
	//
	// OptiScaler's cooperative capture (Exports.cpp's CooperativeCapture), at a set's first evaluation: captureList is
	// a command list of the caller's that runs right before cmdList, with the game's resources in the same states, and
	// takes every read of them for the whole set. cooperative: the caller asks whether the set's later evaluations read
	// none of them (NotCaptured), they then read the dll's copies instead. Neither changes anything for other callers
	NGXResult Evaluate(ID3D12GraphicsCommandList* cmdList, const NGXParameter& params,
		ID3D12GraphicsCommandList* captureList = nullptr, bool cooperative = false);

	// After a set's first evaluation, until the next one: why something after captureList (or without one, after that
	// evaluation's list) may still read a resource of the game's, nullptr where nothing does
	const char* NotCaptured() const { return notCaptured; }

private:
	// What the context was created for, it's recreated when any of it changes
	struct Settings
	{
		uint32_t width = 0;
		uint32_t height = 0;
		DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
		uint32_t initFlags = 0;
		uint32_t uiMode = XEFGD_UI_MODE_AUTO;
		int32_t model = 0;
		WaveMatrix::Path waveMatrix = WaveMatrix::Path::None; // int8 wave matrices for the default network
		bool ownPasses = false; // native D3D12: the context's descriptor heap has room for this fork's (NetworkPort::OwnPasses)

		bool operator==(const Settings&) const = default;
	};

	// Copies of a real frame's inputs, XeFG reads them after the game moved on
	struct Frame
	{
		ComPtr<ID3D12Resource> backbuffer;
		ComPtr<ID3D12Resource> hudless;
		ComPtr<ID3D12Resource> depth;
		ComPtr<ID3D12Resource> mvecs;
		xefgd_frame_t data{};
		bool valid = false;
		bool halved = false;    // depth and mvecs are reduced ones CaptureHalf wrote (half, or 80 % of an upscaler's)
		bool padSplat = false;  // XeFG's motion vector splat is recorded as the dll's padded one
	};

	struct Context
	{
		xefgd_handle_t handle = nullptr;
		ComPtr<ID3D12Resource> outputs[MaxFrames];
		xefgd_2d_t outputBases[MaxFrames]{};
		// The array XeFG gets: outputs, with the game's output in place of the frame being generated when XeFG can write
		// it directly (DLSSG_TO_XEFG_DIRECT_OUTPUT), the same array for every frame of a pair
		ID3D12Resource* outputPtrs[MaxFrames]{};
		// A wrapped first output normally belongs to its evaluation. Keep the same object
		// alive as long as it is present in the pair's immutable ppOutputs.
		ComPtr<ID3D12Resource> firstOutput;
		uint32_t publishedCount = 0;
		uint32_t nextIndex = 0;
		bool mfgCopies = false; // fixed at index 1

		// The previous and the current real frame, ping-ponged between the first two. A capture into a capture list goes
		// to the one neither is in: it may run beside the last set's evaluations, which read both (OptiScaler's capture
		// list on the game's queue, its evaluations on another)
		Frame frames[3];
		uint32_t current = 0;
		uint32_t previous = 1;

		// The previous and the current real frame can be interpolated
		bool pairValid = false;
		uint64_t pair = 0; // goes up by one with each real frame, by more at a cut, and never the same in two contexts

		~Context();
	};

	enum class InterpolateResult
	{
		Interpolated,
		Skipped, // no usable pair, the real frame is shown instead
		Failed,
	};

	// The pass that halves depth and motion vectors (shaders/HalfInputs.hlsl), created at its first use
	struct HalfPass
	{
		// Descriptor sets handed out in turn: command lists recorded a few frames back still use theirs
		static constexpr uint32_t Sets = 16;

		ComPtr<ID3D12RootSignature> rootSignature;
		ComPtr<ID3D12PipelineState> pipeline;
		ComPtr<ID3D12DescriptorHeap> heap;
		uint32_t next = 0;
		bool failed = false;
	};

	// Progress of the network port's kernels in the real and generated frames, see DrawProgressBar
	struct Bar
	{
		ComPtr<ID3D12Resource> strip; // the filled half on top of the empty one, in the outputs' format
		DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
		uint32_t width = 0;
		uint32_t thickness = 0;
	};

	bool CreateContext();
	void DrawProgressBar(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* target, uint32_t done, uint32_t total);
	bool CopyRealPair(ID3D12GraphicsCommandList* list, ID3D12Resource* src, Frame& frame, ID3D12Resource* real);
	bool CaptureRealFrame(ID3D12GraphicsCommandList* cmdList, const NGXParameter& params, bool besideLastSet,
		bool batch, ID3D12Resource* real);
	// valarck: how CaptureHalf can reduce depth and motion vectors: not at all, to half (back buffer sized, upstream's
	// HalfInputs) or to 80 % per axis (an upscaler's, at its render size: TunedScaledInputs)
	enum class Reduce { None, Half, Scaled };
	Reduce HalfUsable(ID3D12Resource* depth, ID3D12Resource* mvecs, const xefgd_frame_t& data) const;
	bool CaptureHalf(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* depth, ID3D12Resource* mvecs, bool depthInverted,
		Frame& frame, bool scaled);
	InterpolateResult Interpolate(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* output,
		uint32_t frameIndex, uint32_t frameCount, float time, bool& direct);
	bool CompatibleOutput(const D3D12_RESOURCE_DESC& desc) const;
	bool DirectOutputUsable(ID3D12Resource* output, uint32_t frameCount) const;

	ComPtr<ID3D12Device> device;
	Settings settings;
	std::shared_ptr<Context> context;
	Bar bar;
	HalfPass halfPass;
	HalfPass copyPass;
	HalfPass scaledPass; // valarck: the 80 % one
	GpuTimer timer;
	bool createFailed = false; // retried when the settings change

	// Fixed at a set's first evaluation for a cooperative caller: the later ones read the back buffer from the dll's
	// copy of it, the game may be writing its own already. And what NotCaptured says
	bool copiesOnly = false;
	const char* notCaptured = "no set evaluated yet";
};
