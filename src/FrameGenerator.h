#pragma once

#include "NGX.h"
#include "Timing.h"
#include "WaveMatrix.h"
#include "XmxUploads.h"
#include "XeFG.h"

#include <wrl/client.h>

#include <memory>
#include <optional>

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

	// Destroys generator once the GPU is done with what it recorded (DeferredDestroy)
	static void Retire(std::shared_ptr<FrameGenerator> generator);

	// What the per-dispatch profile keeps on a D3D12OnVk device that is about to go
	static void ReleaseProfile(ID3D12Device* device);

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
		// The game's, distorted like its image, on their way to the two above (DistortInputs)
		ComPtr<ID3D12Resource> distortedDepth;
		ComPtr<ID3D12Resource> distortedMvecs;
		// The HUDless color for Cleaner UI, while XeFG interpolates the UI and so doesn't get it. The texture stays when a real frame has none
		ComPtr<ID3D12Resource> bare;
		bool bareValid = false;
		// The same with the shown image's colors, where something changes them after it (MatchHudless), which is used in its place
		ComPtr<ID3D12Resource> matched;
		bool matchedValid = false;
		// The game's own 16-bit HDR colors where the two above are HDR10 ones, only where they're needed (CaptureColor)
		ComPtr<ID3D12Resource> exactBackbuffer;
		ComPtr<ID3D12Resource> exactHudless;
		xefgd_frame_t data{};
		bool valid = false;
		bool halved = false;    // depth and mvecs are reduced ones CaptureHalf wrote (Reduce)
		bool padSplat = false;  // XeFG's motion vector splat is recorded as the dll's padded one
	};

	struct HudlessColors; // TunedMatch.inl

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
		ComPtr<ID3D12Resource> converted; // a 16-bit HDR output on its way to one of the game's no shader can write

		// The previous and the current real frame, ping-ponged between the first two. A capture into a capture list goes
		// to the one neither is in: it may run beside the last set's evaluations, which read both (OptiScaler's capture
		// list on the game's queue, its evaluations on another)
		Frame frames[3];
		uint32_t current = 0;
		uint32_t previous = 1;

		// The previous and the current real frame can be interpolated
		bool pairValid = false;
		bool missed = false; // a real frame wasn't captured since the current one: no pair with the next
		uint64_t pair = 0; // goes up by one with each real frame, by more at a cut, and never the same in two contexts
		// The last pair with the image without interface of only one of its frames, and how many in a row there have been
		uint64_t bareWaitPair = 0;
		uint32_t bareWaits = 0;
		std::unique_ptr<HudlessColors> colors; // only once they've been asked for

		Context();

		// XMX networks only: their constants' way to the GPU
		std::unique_ptr<XmxUploads::Context> uploads;

		~Context();
	};

	enum class InterpolateResult
	{
		Interpolated,
		Skipped, // no usable pair, the real frame is shown instead
		Failed,
	};

	// A compute pass of the dll's, created at its first use
	struct Pass
	{
		// Descriptor sets handed out in turn: command lists recorded a few frames back still use theirs
		uint32_t sets;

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

	// 16-bit HDR, which XeFG doesn't take: it gets and gives HDR10 colors, converted at both ends
	bool Hdr16() const { return settings.format == DXGI_FORMAT_R16G16B16A16_FLOAT; }
	DXGI_FORMAT XeFGFormat() const { return Hdr16() ? DXGI_FORMAT_R10G10B10A2_UNORM : settings.format; }

	int32_t PickModel(uint32_t frameCount);
	bool CreateContext();
	void DrawProgressBar(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* target, uint32_t done, uint32_t total);
	HRESULT CreatePass(Pass& pass, D3D12_SHADER_BYTECODE shader, uint32_t views);
	void ConvertHdr(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* target, D3D12_RESOURCE_STATES targetState,
		ID3D12Resource* source, D3D12_RESOURCE_STATES sourceState, xefgd_2d_t base, bool toPq);
	bool CaptureColor(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* source, D3D12_RESOURCE_STATES sourceState,
		xefgd_2d_t base, ComPtr<ID3D12Resource>& copy, ComPtr<ID3D12Resource>& exact, bool keepExact);
	bool WriteOutput(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* output, ID3D12Resource* generated,
		ID3D12Resource* real, D3D12_RESOURCE_STATES realState);
	bool MatchHudless(ID3D12GraphicsCommandList* cmdList, Frame& frame);
	void RecordHudless(ID3D12GraphicsCommandList* cmdList, Pass& pass, const Frame& frame, ID3D12Resource* map, ID3D12Resource* target,
		std::span<const uint32_t> constants, uint32_t x, uint32_t y);
	bool CopyRealPair(ID3D12GraphicsCommandList* list, ID3D12Resource* src, Frame& frame, ID3D12Resource* real);
	bool CaptureRealFrame(ID3D12GraphicsCommandList* cmdList, const NGXParameter& params, uint32_t frameCount,
		bool besideLastSet, bool cooperative, bool batch, ID3D12Resource* real);
	// valarck: how CaptureHalf can reduce depth and motion vectors: not at all, to half (back buffer sized, upstream's
	// HalfInputs) or to 80 % per axis (an upscaler's, at its render size: TunedScaledInputs).
	// Same: only given one size, where theirs differ
	enum class Reduce { None, Half, Scaled, Same };
	Reduce HalfUsable(ID3D12Resource* depth, ID3D12Resource* mvecs, const xefgd_frame_t& data) const;
	bool CaptureHalf(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* depth, ID3D12Resource* mvecs, bool depthInverted,
		Frame& frame, Reduce reduce);
	bool DistortInputs(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* field, const NGXParameter& params,
		ID3D12Resource* depth, ID3D12Resource* mvecs, Frame& frame);
	InterpolateResult Interpolate(ID3D12GraphicsCommandList* cmdList, ID3D12Resource* output,
		uint32_t frameIndex, uint32_t frameCount, float time, bool& direct);
	bool CompatibleOutput(const D3D12_RESOURCE_DESC& desc) const;
	bool DirectOutputUsable(ID3D12Resource* output, uint32_t frameCount) const;

	ComPtr<ID3D12Device> device;
	Settings settings;
	std::shared_ptr<Context> context;
	Bar bar;
	// Depth and motion vectors to half the output's size (shaders/HalfInputs.hlsl), once per real frame
	Pass halfPass{ 16 };
	// Depth and motion vectors distorted like the image (shaders/Distort.hlsl), once per real frame. 1: UINT
	Pass distortPasses[2]{ { 16 }, { 16 } };
	// 16-bit HDR to HDR10 and back (shaders/HdrConvert.hlsl), up to 7 times per real frame
	Pass hdrPass{ 128 };
	Pass copyPass{ 16 };
	Pass scaledPass{ 16 }; // the 80 % one
	Pass takePass{ 4 }, matchPass{ 16 }; // the HUDless image's colors (TunedMatch.inl)
	GpuTimer timer;
	std::shared_ptr<GpuProgress> progress = std::make_shared<GpuProgress>();
	bool createFailed = false; // retried when the settings change
	std::optional<bool> autoMultiFrame; // Auto takes model 16 above 2x on the device's GPU, unset until the first real frame
	bool logsTimes = false;  // the log has the GPU times on the device's GPU
	uint64_t lastReal = 0;   // when the last real frame was captured, in ms, where logsTimes
	int32_t pickedModel = 0; // Plugin::options.model at the last real frame
	uint32_t otherNetwork = 0; // real frames in a row whose frame count asked for the other network

	// Fixed at a set's first evaluation for a cooperative caller: the later ones read the back buffer from the dll's
	// copy of it, the game may be writing its own already. And what NotCaptured says
	bool copiesOnly = false;
	const char* notCaptured = "no set evaluated yet";
};
