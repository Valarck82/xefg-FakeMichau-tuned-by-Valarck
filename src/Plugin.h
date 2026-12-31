// The dlssg-to-xefg tab of OptiScaler's menu. Its settings are kept in [Plugin.<name>] of OptiScaler.ini when this dll
// is in OptiScaler's custom\<name>\dlssg, without OptiScaler the defaults are used
#pragma once

#include "TunedMap.h"
#include "WaveMatrix.h"

#include <atomic>
#include <cstdint>
#include <string>

namespace Plugin
{
	// The tab's Variant: what the network port's kernels run on
	enum class WaveMatrices : int32_t
	{
		Off, // Stock: XeFG's own shaders
		Auto, // int8 dot products where the device prefers them (D3D12OnVk::IntegerDotProducts, WaveMatrix::Support::dots),
		      // else the CUDA kernels where they run, else AMD intrinsics where there, else LinAlg; on Vulkan cooperative
		      // matrices, which an NVIDIA GPU only runs when they're picked (FrameGenerator.cpp PickWaveMatrix)
		AmdIntrinsics,
		LinAlg,
		CooperativeMatrix, // Vulkan
		DotProduct,        // int8 dot products, both APIs
		Cuda,              // CUDA kernels on NVIDIA's tensor cores, both APIs
	};

	// One setting for both APIs: a pick that is the other API's counts as Auto
	constexpr WaveMatrices ForApi(WaveMatrices picked, bool vulkan)
	{
		const bool vulkanPick = picked == WaveMatrices::CooperativeMatrix;
		const bool d3d12Pick = picked == WaveMatrices::AmdIntrinsics || picked == WaveMatrices::LinAlg;
		return (vulkan ? d3d12Pick : vulkanPick) ? WaveMatrices::Auto : picked;
	}

	struct Options
	{
		// What the dll's own kernels for whole parts of the default network (NetworkPort) run on, where the GPU has it
		std::atomic<WaveMatrices> waveMatrices = WaveMatrices::Auto;
		// XeFG's number of the network (XeFGModels), 0: Auto. 17 and 15 count as Auto where they can't run, 16 as 18
		// (FrameGenerator::PickModel)
		std::atomic<int32_t> model = 0;
		// XeFG interpolates the UI with the scene. Off lets it composite the UI from the game's HUDless color, where
		// the game gives one
		std::atomic_bool uiInterpolation = true;
		// 3X and 4X: XeFG's flow nets run at 0.5 like they do above 4X and at chosen times, so that the generated
		// frames of a pair share them (NetworkPort::Pair). Default network
		std::atomic_bool shareFlows = true;
		// Model 17: its flow nets run at 0.5 and may be shared, as model 18's (NetworkPort::BeginCm). Not in the tab, for
		// testers: CmFlows in the ini, DLSSG_TO_XEFG_CM_FLOWS=0
		std::atomic_bool cmFlows = true;
		// Depth and motion vectors that come at the back buffer's size, or up to 1.9 times smaller, go to XeFG at half of
		// it per axis (FrameGenerator::CaptureHalf)
		std::atomic_bool halfInputs = true;
		// The final blend is the dll's own, which samples moving textures sharper (shaders/SharpBlend.hlsl). Default network
		std::atomic_bool sharpBlend = true;
		std::atomic<int32_t> sharpActive = 0; // Last composition: 0 XeFG's blend, 1 a pass of its own, 2 in the dll's composition. Not persisted
		// On vkd3d-proton, where its D3D12 has int8 wave matrices or the port's dot products and its Vulkan device the
		// network port's cooperative matrices, or where the Vulkan device runs the port's int8 dot products, or its
		// CUDA kernels and those are picked or Auto's: XeFG runs on a D3D12OnVk device over the Vulkan device (Exports.cpp). Off:
		// on vkd3d-proton's D3D12. Otherwise XeFG runs where the matrices are
		std::atomic_bool vkd3dVulkan = true;
		// Not in the tab, for testers: how the XMX networks' constants get to the GPU (XmxUploads::Mode), and another
		// interpolation time in every pair, which gives those networks new ones each time
		std::atomic<int32_t> xmxUploads = 2;
		std::atomic_bool xmxTimeTest = false;
		// Not saved
		std::atomic_bool debugLines = false;
		// Colors what Cleaner UI found: ours by the game's HUDless image (shaders/tuned/TunedHudShow.comp), and FakeMichau's in the Vulkan games
		// where that one runs, as his Show did (MichauVulkan.inl)
		std::atomic_bool cleanUiOverlay = false;

		// This fork's speed-ups. Where nothing is saved, they're as Apply recommended leaves them: the ones that
		// preserve the image are on, each where the device and the mode have it, and the others are off. The parts of the default network that may be reused between
		// evaluations run in full on 1 of every N (1: every time, 2 to 6), see NetworkPort's Reuse. Saved in
		// OptiScaler.ini; the DLSSG_TO_XEFG_* variables give the values where nothing is saved
		std::atomic<int32_t> deepReuse = 1;   // the fusion U-Net's layers 2 through 6
		std::atomic<int32_t> coarseReuse = 1; // the coarse flow net but its head
		std::atomic<int32_t> refineReuse = 1; // the refinement flow net's deep convs
		// Each time the camera's turn per frame (averaged over 3 real frames) has changed by this much more against
		// the last full run, the reused parts come down a step toward running every time (0: off). Ini key
		// ReuseTurnStep
		std::atomic<float> reuseMotion = 0.01f;
		// XeFG writes the generated frame straight into the game's output: 0 off, 1 at 2X, 2 at 2X and a pair's first
		// generated frame at 3X and up
		std::atomic<int32_t> directOutput = 2;
		// Not saved: GPU time of every dispatch in the log (costs ~40 us per dispatch)
		std::atomic_bool profile = false;
		// valarck: the fusion U-Net runs at 0 full, 1 three quarters or 2 half of XeFG's input size per axis, its
		// input resampled and its output interpolated back (NetworkPort's RecordUNet). On int8 dot products, half on CUDA, AMD's
		// wave matrices, cooperative matrices and Stock too
		std::atomic<int32_t> unetScale = 0;

		// Latched once per real frame. Independent of Direct output for the first generated frame.
		std::atomic_bool mfgCopies = true;

		// The reuses' full runs on different real frames (NetworkPort's Reuse), so that
		// no frame pays for all of them. Ini key ReuseStagger
		std::atomic_bool reuseStagger = false;

		// At 4X and up the generated frames away from a pair's middle run the U-Net at 1/2, the middle one at
		// unetScale (NetworkPort's RecordUNet). Ini key UNetSideHalf. Off by default and left out of the presets
		std::atomic_bool unetSideHalf = false;

		// Always on. The Vulkan path validates each warp/composition pair.
		std::atomic_bool opticalCompose = true;
		std::atomic_bool opticalActive = false; // Last composition, not persisted

		// XeFG's warp (42068B) rewritten for RDNA 2 (TunedWarp.inl): the same bytes with about half the
		// instructions. With opticalCompose none of its images is stored, and the composition blends the colors without the
		// rounding to 10 bits they had there: up to 1/1023 of difference, towards the exact blend.
		// Always on.
		// In the wave size the driver picks
		std::atomic_bool fastWarp = true;
		std::atomic<int32_t> fastWarpActive = 0; // Last warp: 0 XeFG's, 1 rewritten, 2 by the motion map. Not persisted
		// With the rewritten warp on, NVIDIA's driver is asked to keep optimizing the shaders, whatever the CPU is doing
		// (FrameGenerator.cpp). It's for the whole device, and NVIDIA says that it may cost frame rate, which the dll's GPU
		// time doesn't show: Advanced has a switch for it
		std::atomic_bool driverOptimizes = false;

		// Some of the fusion U-Net's and the refinement net's kernels rewritten or regrouped for RDNA 2, measured at 1440p
		// (TunedNetworks.h), the same bytes, and seven layers of the fusion U-Net with fewer products, by XeFG's weights
		// (TunedProducts.h), at any size. Always on
		std::atomic_bool fastNetworks = true;
		// Dedicated RDNA 2 kernels, on unless turned off in the menu. The damaged images that were reported with them up to v22.1 haven't
		// been seen since every object has hashes of its own (aco/Flow.h), and NetworkPort compares what they write
		std::atomic_bool acoEnabled = true;
		// The same for RDNA 3 and 4, whose networks run on wave matrices (aco/Overclockers.h). Off until it's turned on in the menu: nobody has run
		// these on a GPU yet
		std::atomic_bool acoMatricesEnabled = false;
		std::atomic_bool acoDxMatrices = false; // this GPU's native kernels are the matrix ones
		// Native path. Pending, active or DXIL fallback.
		std::atomic_int acoDxStatus = 0;
		std::atomic_bool acoDxAvailable = false;
		// Measured, and the regular kernels stay in every net: they were at least as fast
		std::atomic_bool acoDxSlower = false;
		std::atomic_bool acoDxMeasuring = false; // RDNA 3 and 4: which kernels are faster isn't settled yet
		// This GPU's driver doesn't run the native kernels right (NetworkPort's CollectAcoCheck), they stay off
		std::atomic_bool acoDxWrong = false;
		// Not on Linux: RADV compiles with ACO anyway, and the dedicated SPIR-V kernels gained some 0.5 % there.
		bool UseDedicatedAco() const { return acoDxAvailable && (acoDxMatrices ? acoMatricesEnabled.load() : fastNetworks && acoEnabled) && !acoDxWrong; }
		// XeFG's passes that share no memory run beside each other, without the barrier between them (TunedWaits.h): the same
		// passes and the same bytes. Always on
		std::atomic_bool skipWaits = true;

		// XeFG's motion vector splat for games with inverted depth, with half the writes (TunedSplat.inl): the same bytes for
		// the motion map, the only one that reads it. With opticalCompose and fastWarp. Ini key ColumnSplat, off by default. Without
		// it the splat is a padded one (FrameGenerator's padSplat), which this one loses edges against: only in maximum savings
		std::atomic_bool columnSplat = false;
		std::atomic_bool columnSplatActive = false; // Last splat: ours. Not persisted

		// The game's interface, which XeFG gets drawn into
		// the frames, is found once per real frame (shaders/tuned/TunedHud.comp) and the composition takes neither its copies carried along
		// with the scene nor a moved one where it is. Changes the image. With opticalCompose and fastWarp.
		std::atomic_bool cleanUi = true;
		// Last composition, not persisted. 1: the interface found in the two real frames, 2: by the game's HUDless image
		// (shaders/tuned/TunedHudBare.comp), which it takes on its own wherever there's one that is of use, 3: by it, but nothing has moved yet
		// to tell whether it's right, 4: by nothing, nvngx's image isn't of use now (hudlessNvngx), 5: FakeMichau's passes,
		// in Vulkan games (MichauVulkan.inl)
		std::atomic<int32_t> cleanUiActive = 0;
	};

	inline Options options;

	enum class Xmx : int32_t
	{
		Unknown, // XeFG hasn't looked at a GPU yet
		Supported,
		Unsupported,
	};

	// The GPU is Intel's, known from the first real frame on like the ones below
	inline std::atomic_bool intel = false;
	// The GPU has XMX. Models 15 and 17 don't need it
	inline std::atomic_bool hasXmx = false;
	// The GPU runs models 15 and 17
	inline std::atomic_bool cmModels = false;
	// Model 16 can run: libxess_fg.dll takes it and Intel's file with its shaders is there
	inline std::atomic_bool model16 = false;
	// Models XeFG couldn't start where another one could, a bit each
	inline std::atomic<uint32_t> failedModels = 0;
	inline bool ModelFailed(int32_t model) { return failedModels >> model & 1; }
	inline void SetModelFailed(int32_t model) { failedModels |= 1u << model; }

	// The two ways to int8 wave matrices (WaveMatrix)
	inline std::atomic<Xmx> amdIntrinsics = Xmx::Unknown;
	inline std::atomic<Xmx> linAlg = Xmx::Unknown;
	// and for Vulkan's int8 cooperative matrices and either API's dot products, which the network port's kernels use
	inline std::atomic<Xmx> cooperativeMatrices = Xmx::Unknown;
	inline std::atomic<Xmx> dotProducts = Xmx::Unknown;
	// and for the CUDA kernels of NVIDIA GPUs with tensor cores (NvCuda)
	inline std::atomic<Xmx> cuda = Xmx::Unknown;
	// Depth and motion vectors of the last real frame are ones Options::halfInputs applies to
	inline std::atomic_bool halfInputsUsable = false;
	// The game gave a HUDless color with its last real frame
	inline std::atomic_bool hudlessProvided = false;
	// And where from, as people know it. OptiScaler: by one of its inputs, but it can't be told which
	enum class HudlessFrom { OptiScaler, Nvngx, Streamline, HudFix, FsrFg, XeFg };
	inline std::atomic<HudlessFrom> hudlessFrom = HudlessFrom::OptiScaler;
	// The input that OptiScaler started with, by its settings
	inline std::atomic<HudlessFrom> optiInput = HudlessFrom::OptiScaler;
	const char* HudlessName();
	// nvngx gives one, or did until a moment ago, as before XeFG's context was created again. Cleaner UI goes by it alone then: it never finds the
	// UI on its own there
	inline std::atomic_bool hudlessNvngx = false;
	// Of what moves, how much differs from it, in %, the last time that it was looked at. -1: it wasn't yet
	inline std::atomic<int32_t> hudlessShare = -1;
	inline std::atomic_bool hudlessSame = false;  // none of it, so there's nothing to clean
	inline std::atomic_bool hudlessOther = false; // and that is as in another frame
	inline std::atomic_bool hudlessLacks = false; // or it goes along with the scene, which it lacks a part of
	// Whether the HUDless image has the shown one's colors. Own: as the game gives it. Asked: it differs as if something changed them
	// afterwards, which FrameGenerator learns then. Matched: it's given with that change (TunedMatch.inl). Refused: it isn't right with it either
	enum class HudlessColors { Own, Asked, Matched, Refused };
	inline std::atomic<HudlessColors> hudlessColors = HudlessColors::Own;
	inline std::atomic_bool hudlessUnmatched = false; // it was tried, and it isn't right either
	// It's in use as the game gives it, but differs in more than the interface would, as with a film grain after it: with the change it's better
	inline std::atomic_bool hudlessRough = false;
	inline std::atomic_bool hudlessHeld = false; // another screen, as a menu, is over the scene
	// How many times more the image with the change may turn out not to be right before what was learnt is thrown away. It starts at Trusted once
	// it has been right, and what is over the scene for a while, as a menu, says nothing of it
	constexpr int32_t Trusted = 64;
	inline std::atomic<int32_t> hudlessTrust = 0;
	// The mods in the game that may be why the image isn't right, or none, for the tab
	std::string HudlessMods();
	// The game's device is vkd3d-proton's and Options::vkd3dVulkan decides where XeFG runs
	inline std::atomic_bool vkd3dVulkanAvailable = false;
	// and its Vulkan device runs the CUDA kernels, which XeFG moves there for while they are the pick or Auto's
	inline std::atomic_bool vkd3dCuda = false;
	// The frame generator that ran last is on Vulkan: the tab offers that API's variants
	inline std::atomic_bool vulkan = false;

	// What the device and the mode of the frame generator that ran last can take of this fork's options: the tab leaves the rest out, and Measure doesn't measure it. Until one has run it
	// isn't known, and all are there
	struct Offers
	{
		std::atomic_bool defaultNetwork = true; // not the XMX one: Sharper motion
		std::atomic_bool ownPasses = true;      // Optical warp in composition, Rewritten warp
		std::atomic_bool columnSplat = true;    // Faster splat, which needs them
		std::atomic_bool columnSplatFits = true; // and the game's depth and motion vectors are ones that it's for
		std::atomic_bool cleanUi = true;        // and Cleaner UI
		std::atomic_bool sharpAlone = false;    // it and Sharper motion are FakeMichau's passes (D3D12OnVk::SharpAlone), which go together
		// What isn't there because its shaders couldn't be created: of these four, which the tab leaves out, and Faster networks
		std::atomic_bool warpsFailed = false, splatFailed = false, cleanUiFailed = false, networksFailed = false;
		std::atomic_bool portFailed = false, sharpPassFailed = false; // and the network port, and Sharper motion in a pass of its own
		// The first two in one of their modes: with Sharper motion on or off, and UI interpolation on or, the Hudless ones, off
		std::atomic_bool sharperFailed = false, sharperHudlessFailed = false, plainFailed = false, plainHudlessFailed = false;
		std::atomic_bool fastNetworks = true;
		std::atomic_bool skipWaits = true;
		std::atomic_bool reuse = true;          // the network port runs, or XeFG's own default network
		std::atomic_bool unetScale = true;      // on all of the port's paths but LinAlg, or on XeFG's own default network
		std::atomic_bool unetThreeQuarters = true; // only on the first
		std::atomic_bool driverOptimizes = false; // NVIDIA's driver on native D3D12 can be asked to keep optimizing
	};
	inline Offers offers;
	// Last full runs with the dedicated RADV kernels. Bit 0 coarse, bit 1 refinement, bit 2 creation failed.
	inline std::atomic_uint acoUNet = 0; // Last recorded U-Net: bit 0 deep, bit 1 dynamic, bit 2 reduced resolution
	inline std::atomic_bool acoUNetFailed = false;
	inline std::atomic_uint acoStatus = 0;

	// Optical warp in composition and Rewritten warp haven't been seen running on this GPU's maker: they start off, unless they were turned
	// on before. Cleaner UI, which needs them, turns them on and off there
	void LeaveWarpsOff();
	inline std::atomic_bool warpsByCleanUi = false;

	// Where XeFG runs in a game on vkd3d-proton: on its D3D12 or on the Vulkan device behind it
	enum class Vkd3d { None, D3D12, Vulkan };

	// One real frame of the frame generator that ran last
	struct Status
	{
		uint32_t width = 0;
		uint32_t height = 0;
		uint32_t generatedFrames = 0; // between two real frames
		bool hudless = false;
		int32_t model = 0; // XeFG's number (XeFGModels)
		WaveMatrix::Path waveMatrix = WaveMatrix::Path::None;
		bool failed = false; // no XeFG context
		bool hdr16 = false;  // 16-bit HDR (scRGB) back buffer, XeFG gets it as HDR10
		Vkd3d vkd3d = Vkd3d::None;
	};

	void Report(const Status& status);

	// What the check of ACO's kernels found when it turned them off (NetworkPort's CollectAcoCheck), for the menu: a screenshot then has it
	void ReportAcoFault(std::string found);

	// Once per real frame: the options and the generated frames in the log, when they have changed, for the ones that people send
	void LogOptions(uint32_t generatedFrames);

	// Once per pair of real frames with Cleaner UI: whether it had what it learnt with the pair before. If it goes on without, it's logged
	void CleanUiPair(bool remembered);

	// Cleaner UI starts to go by the game's HUDless image, or stops because the image can't be one: share is how much of the screen has been
	// different from the shown one, in %
	void CleanUiImage(const TunedMap::BareWatch& watch);
	// And the single pairs that go without while it does, once per pair
	void CleanUiPairs(TunedMap::BareWatch& watch);

	// What Cleaner UI went by in a composition (Options::cleanUiActive), which the log tells whenever it changes for good
	void CleanUiRuns(int32_t active);
	// And what a composition that could go by it and didn't went by: 4, or 0 with Cleaner UI off
	inline int32_t CleanUiWaits() { return options.cleanUi && hudlessNvngx ? 4 : 0; }
} // namespace Plugin
