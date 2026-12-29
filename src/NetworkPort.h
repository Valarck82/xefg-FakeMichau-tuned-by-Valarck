#pragma once

#include "WaveMatrix.h"

#include <d3d12.h>

#include <cstddef>
#include <cstdint>
#include <span>

// Runs whole parts of XeFG's default network with the dll's own kernels on int8 wave matrices (native D3D12, and
// Vulkan's cooperative matrices through D3D12OnVk, once a self-test on the GPU found the layout the kernels need), or on
// int8 dot products (DXIL kernels on D3D12, SPIR-V ones through D3D12OnVk), or with its convolutions on NVIDIA's tensor
// cores through CUDA kernels in the command list (NvCuda.h, after a self-test too; the rest as on dot products): while
// XeFG records a frame into the game's command list, the dispatches of a ported part are captured instead of recorded
// (their bindings and root constants), and at the part's last one the port records its own chain, which reads XeFG's
// inputs and writes XeFG's output of that part through XeFG's own descriptors, same bits. XeFG's weights are repacked
// into the port's layouts on the GPU the first time. Ported: the coarse flow net (6468, 11764, 12068 x6, 6972) and
// the refinement flow net (16432, 20336, 20832 x6, 5860) and the fusion U-Net (47728 .. 35852, 12 dispatches).
// The kernels are created on a worker thread, a part runs XeFG's own shaders until all of its kernels are there.
// DLSSG_TO_XEFG_PORT=0 turns the port off for good
namespace NetworkPort
{
	// In every log, to tell a game where a kernel can't be created from another where it can, on the same GPU: D3D12's runtime, the driver and
	// where the device may come from. Before WaveMatrix hooks it. input: one of the game's resources
	void LogDevice(ID3D12Device* device, ID3D12Resource* input);

	// libxess_fg created pipeline state pso from shader blob (its own bytecode, before any replacement) and rootSignature,
	// the one it sets for it
	void OnPipeline(ID3D12PipelineState* pso, ID3D12RootSignature* rootSignature, const void* blob, size_t size);

	// The dll's shader for one of XeFG's (blob) that is replaced whatever the path, empty for every other: the flow
	// upsample, which then scales its flows (XeFGFlowUp.hlsl), and the stem, which gives the same bits in less time
	// (XeFGStem.hlsl) on the GPUs it's faster on. DLSSG_TO_XEFG_STEM=0 or 1 decides that for any
	std::span<const uint8_t> Replacement(ID3D12Device* device, const void* blob, size_t size);

	// The pipeline of a shader Replacement gave couldn't be created, XeFG's own runs from now on. Without the dll's flow
	// upsample flows aren't scaled. why: for the log
	void ReplacementFailed(std::span<const uint8_t> replacement, const char* why);


	// XeFG records into list between Begin and End on this thread; path: the wave matrices or dot products the port's
	// kernels use, None records XeFG's own dispatches. time: the generated frame's interpolation time when it isn't one of those
	// XeFG's 2X to 4X use, 0 when it is. XeFG's flow nets are only accurate at those, so for any other time they run
	// at 0.5 and the flow upsample scales their flows to it. DLSSG_TO_XEFG_FLOW_TIME=0 gives them the frame's time
	// instead
	//
	// pair: with a key, the generated frames of a pair share the flow nets when those run at 0.5 (time above 0): the
	// evaluation with first set runs them, the ones after it with the same key leave their dispatches out and scale the
	// flows XeFG's buffers still hold. They must be evaluations of the same two real frames on the same XeFG context
	struct Pair
	{
		const void* key = nullptr; // null: every evaluation runs the flow nets
		bool first = true;
		uint32_t index = 0, count = 1; // the generated frame's position in its pair (0 based) and the pair's frames
	};

	//
	// paddedSplat: XeFG's motion vector splat is recorded as the dll's own (shaders/XeFGSplatPadded.hlsl), for depth
	// and motion vectors smaller than the output. DLSSG_TO_XEFG_PADDED_SPLAT=0 keeps XeFG's
	//
	// sharp: the generated frame's final blend is the dll's (shaders/SharpBlend.hlsl), which keeps the detail of moving
	// textures
	//
	// The two real frames of a pair as XeFG gets them so that it has no interface to drag along: the game's images without it, where they are
	// right (shaders/tuned/TunedCleanFrame.comp). The newer one is written with a pair's first evaluation, when all that takes them is ready
	// (CleanFrameWanted), and it's the older one of the next pair. All of them in the state that XeFG takes its inputs in
	struct CleanFrames
	{
		ID3D12Resource* shown[2]{};
		ID3D12Resource* clean[2]{}; // null if there's none
		bool first = false;   // the pair's first evaluation
		bool written = false; // the newer one was
		bool goes = false;    // XeFG has to get both in this evaluation, whose composition puts the interface back. Never without that
	};
	// Whether a pair's newer real frame can be written without interface, or was, and what for: Cleaner UI ran by the game's images in the last
	// evaluation of this context's
	bool CleanFrameWanted(uint64_t uiPair, uint32_t width, uint32_t height);

	// own: this fork's warp and composition on native D3D12 (TunedNative.inl), for a context created inside a HeapScope
	struct OwnPasses
	{
		bool on = false;
		uint64_t uiPair = 0; // the pair of real frames for Cleaner UI, 0: off
		ID3D12Resource* uiBare[2]{}; // the older and the newer of them without interface, null if the game doesn't give both
		CleanFrames* clean = nullptr; // with those, and uiPair's
		bool stillUi = false; // Cleaner UI is on, for FakeMichau's passes in Vulkan games (MichauVulkan.inl), whatever on says
	};
	//
	// stock: the reuse options and the U-Net at 1/2 act on XeFG's own networks too, model 18's, where path is None
	void Begin(ID3D12GraphicsCommandList* list, WaveMatrix::Path path, float time, Pair pair = {}, bool paddedSplat = false,
		bool sharp = false, OwnPasses own = {}, bool stock = false);
	// Begin for XeFG's model 17, whose flow nets are Intel's CM kernels: they run at 0.5 for every frame, the flows are
	// scaled to time (the generated frame's, always given) and with a key shared like above. Returns the time XeFG has to
	// be given for it, 0 where it has to run as it is. DLSSG_TO_XEFG_FLOW_TIME=0 turns this off too
	float BeginCm(ID3D12GraphicsCommandList* list, float time, Pair pair, bool paddedSplat);
	void End();

	// While it lives, and with on, the descriptor heap that XeFG creates on this thread has room for the descriptors of OwnPasses
	class HeapScope
	{
	public:
		HeapScope(ID3D12Device* device, bool on);
		~HeapScope();
		HeapScope(const HeapScope&) = delete;
		HeapScope& operator=(const HeapScope&) = delete;
	};

	// BarrierHook got a call. True: it's recorded later
	bool TakeBarriers(ID3D12GraphicsCommandList* list, UINT count, const D3D12_RESOURCE_BARRIER* barriers);

	// DLSSG_TO_XEFG_CM_FLOWS=18, for development: model 18's evaluations go through BeginCm too, which has to give the
	// images its own scaling gives
	bool CmFlowsOnHlsl();

	// Drops everything the port holds of device (kernels, buffers, XeFG's pipelines) and waits for the worker to be
	// done with it: for a device whose owner is about to destroy what it stands on (D3D12OnVk)
	void Release(ID3D12Device* device);

	// valarck: with no XeFG context left to record, on native D3D12, gives back the buffers and images it has for them, which come again with
	// the next one. Not its kernels, which can take half a minute to create. The GPU may not be using any of it
	void Trim();

	// The subgroup size one of the port's SPIR-V kernels (blob) is built for: the dot product kernels' own, 32 for the
	// others, whose 16x16x16 cooperative matrices are spread over 32 invocations
	uint32_t SubgroupSize(const void* blob);
	bool AcoKernel(const void* blob);

	// The cooperative matrix self-test found another layout than the kernels', or never answered: XeFG's shaders run
	// on that device from now on
	bool MatricesFailed(ID3D12Device* device);

	// What of OwnPasses is off because one of its kernels couldn't be created: XeFG's passes run in its place from now on
	struct OwnFailures
	{
		bool warps = false; // and all the others, which need them
		bool splat = false;
		bool cleanUi = false;
		bool networks = false; // Faster networks, which has nothing to do with the others
		// The warps too, but only while Sharper motion is on, with UI interpolation on or off, or while it's off, the same
		bool sharper = false, sharperHudless = false, plain = false, plainHudless = false;
		bool port = false;      // the network port, and Faster networks and all of the reuse with it
		bool sharpPass = false; // Sharper motion where it isn't in the composition
		bool scale = false;     // the U-Net at a reduced resolution
	};
	OwnFailures OwnPassesFailed();

	// Something of the CUDA kernels failed on device (a kernel's creation, a launch, the self-test): XeFG's shaders run
	// there while they stay the path, so Auto goes on to what it has after them
	bool CudaFailed(ID3D12Device* device);

	// How many of the network's 3 parts (coarse flow net, refinement flow net, fusion U-Net) the port's kernels ran
	// when XeFG last recorded them
	uint32_t PortedParts();
	constexpr uint32_t Parts = 3;

	// Kernels created of the ones queued since the queue was last empty, 0 of 0 when idle
	struct KernelProgress
	{
		uint32_t done = 0;
		uint32_t total = 0;
	};

	KernelProgress Progress();

	// The real frame's camera axes (zero when the game gives none), once per real frame: reuse runs the reused parts
	// in full again when the camera's rotation per frame changed since their last full run
	void Camera(const float forward[3], const float right[3]);

	// The next evaluation runs every reused part in full (a reset, a skipped pair, a new XeFG context)
	void ResetReuse();
} // namespace NetworkPort
