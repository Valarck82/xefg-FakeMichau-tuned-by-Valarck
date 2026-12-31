#include "NetworkPort.h"
#include "BarrierHook.h"
#include "D3D12OnVk.h"
#include "D3D12Vtables.h"
#include "Log.h"
#include "Plugin.h"
#include "NvCuda.h"
#include "RealVendor.h"
#include "Util.h"
#include "Vkd3d.h"
#include "VtableHooks.h"
#include "shaders/PortCoarse.h"
#include "shaders/PortCoop.h"
#include "shaders/PortCoopRdna3.h"
#include "shaders/PortConvAgs.h"
#include "shaders/PortConvAgsEarly.h"
#include "shaders/PortConvLinAlg.h"
#include "shaders/PortConvLinAlgK32.h"
#include "shaders/PortConvLinAlgK32Rtx50.h"
#include "shaders/PortConvRdna3.h"
#include "shaders/PortCudaCopy.h"
#include "shaders/PortCudaHalf.h"
#include "shaders/PortCudaLayout.h"
#include "shaders/PortDot.h"
#include "shaders/tuned/AcoRdna2.h"
#include "shaders/tuned/AcoUNet.h"
#include "shaders/tuned/AcoUp.h"
#include "shaders/PortDotDxil.h"
#include "shaders/PortDotLlpc.h"
#include "shaders/PortRefine.h"
#include "shaders/PortRefineDot.h"
#include "shaders/PortRefineLinAlg.h"
#include "shaders/PortRefineRdna3.h"
#include "shaders/PortUNetAgs.h"
#include "shaders/PortUNetAgsEarly.h"
#include "shaders/PortUNetLinAlg.h"
#include "shaders/PortUNetLinAlgK32.h"
#include "shaders/PortUNetLinAlgK32Rtx50.h"
#include "shaders/PortUNetRdna3.h"
#ifdef WMMA_EMULATION
#include "shaders/PortConvLinAlgK32Emu.h"
#include "shaders/PortConvLinAlgK32EmuRtx50.h"
#include "shaders/PortUNetLinAlgK32EmuRtx50.h"
#include "shaders/PortLinAlgK32Emu.h"
#include "shaders/PortUNetLinAlgK32Emu.h"
#include "shaders/PortCoopRdna3Emu.h"
#include "shaders/PortConvRdna3Emu.h"
#include "shaders/PortRefineRdna3Emu.h"
#include "shaders/PortUNetRdna3Emu.h"
#endif
#include "shaders/PortUNetUp.h"
#include "shaders/tuned/TunedSharpBlend.h"
#include "shaders/michau/Kernels.h"
#include "shaders/tuned/TunedMichauColumns.h"
#include "shaders/XeFGFlowScale.h"
#include "shaders/XeFGFlowUp.h"
#include "shaders/XeFGSplatPadded.h"
// This fork
#include "shaders/tuned/TunedUNetScale.h"
#include "shaders/tuned/TunedUNetFast.h"
#include "shaders/tuned/TunedNetworksDxil.h"
#include "TunedMap.h"
#include "TunedProducts.h"
#include "shaders/tuned/TunedUNetProducts.h"
#include "shaders/tuned/TunedUNetScaleDxil.h"
#include "shaders/tuned/TunedUNetWmma.h"
#include "shaders/XeFGSplatPaddedCm.h"
#include "shaders/XeFGSplatPaddedInverted.h"
#include "shaders/XeFGStem.h"

#include <Windows.h>
#include <dxgi1_4.h>
#include "aco/Direct22.h"
#include "aco/OverclockersDirect.h"
#include "aco/Check.h"
#include "aco/Trial.h"
#include "Timing.h"
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <initializer_list>
#include <span>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <format>
#include <initializer_list>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <ranges>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

using Microsoft::WRL::ComPtr;
using Path = WaveMatrix::Path;

namespace
{
	// XeFG 1.3.4's shaders the port replaces, by size and FNV-1a 64 hash of the whole blob. The flow nets' shaders come
	// in two sets, XeFG creates one by the DXGI adapter's vendor (AMD, any other): same dispatches, bindings, constants
	// and weights, and the same outputs, only the shader code differs. The heads and the U-Net's are the same blobs in
	// both. The size comments are those of the AMD set
	enum class Layer : uint8_t
	{
		CoarseIn,    // 6468
		CoarseDown,  // 11764
		CoarseConv,  // 12068
		CoarseHead,  // 6972
		RefineIn,    // 16432
		RefineDown,  // 20336
		RefineConv,  // 20832
		RefineHead,  // 5860
		UNet0,       // 47728, the fusion U-Net's layers in XeFG's order (35852 is layers 9 and 11)
		UNet1,       // 53304
		UNet2,       // 54196
		UNet3,       // 54224
		UNet4,       // 56256
		UNet5,       // 57376
		UNet6,       // 56280
		UNet7,       // 57372
		UNet8,       // 35316
		UNet9,       // 35852
		UNet10,      // 28764
		FlowUp,      // 3892, not ported: replaced by XeFGFlowUp.hlsl, which scales the flows
		Stem,        // 38704, replaced by XeFGStem.hlsl. The sharp blend needs what it was bound to (SharpBlend.hlsl)
		StemLow,     // 41888, the same for depth and motion vectors smaller than the output (two, by the depth's direction)
		Blend,       // 6032, replaced by SharpBlend.hlsl while that is on
		Splat,       // 4004, the motion vector splat for inverted depth (TunedNative.inl)
		UNetOther,   // other versions of the U-Net's, not ported: only known not to touch the warp's images (NativeSeen)
	};

	struct Known
	{
		size_t size;
		uint64_t hash;
		Layer layer;
		uint32_t clamp; // of the sums before requantizing
	};

	constexpr Known KnownShaders[] = {
		{ 6468, 0x021b07c6f988f1b3, Layer::CoarseIn, 65536 },
		{ 11764, 0xd4442f2667a7866c, Layer::CoarseDown, 131072 },
		{ 12068, 0x1f938761d8d596fb, Layer::CoarseConv, 65536 },
		{ 12068, 0xff2addc12427364c, Layer::CoarseConv, 131072 },
		{ 6972, 0x230a9c2c11eaaf3e, Layer::CoarseHead, 131072 },
		{ 16432, 0x060fddff6d47a1b9, Layer::RefineIn, 131072 },
		{ 20336, 0x84c9f8bc7a65a6e8, Layer::RefineDown, 131072 },
		{ 20832, 0x8fa295ed29c0e8fe, Layer::RefineConv, 65536 },
		{ 20832, 0x4716f16ed792e49f, Layer::RefineConv, 131072 },
		{ 5860, 0x70ecb216a19116ad, Layer::RefineHead, 131072 },
		{ 7004, 0xba22b3367bf2b905, Layer::CoarseIn, 65536 },
		{ 13592, 0x2c92381e99dfe77d, Layer::CoarseDown, 131072 },
		{ 13704, 0x11e9e499a6cc469e, Layer::CoarseConv, 65536 },
		{ 13704, 0xf751af3965a7e809, Layer::CoarseConv, 131072 },
		{ 18264, 0x39a241b9b28c52e6, Layer::RefineIn, 131072 },
		{ 23508, 0xce3d0c05362738f7, Layer::RefineDown, 131072 },
		{ 23912, 0xadd67a1f7bdd508a, Layer::RefineConv, 65536 },
		{ 23912, 0xacdcb7bf292678d8, Layer::RefineConv, 131072 },
		{ 47728, 0xe1baf9b34c7b55d1, Layer::UNet0, 0 },
		{ 53304, 0xc186d009be4ccbd1, Layer::UNet1, 0 },
		{ 54196, 0x10c80c9b41dc5a1f, Layer::UNet2, 0 },
		{ 54224, 0x4aad591e03412844, Layer::UNet3, 0 },
		{ 56256, 0x48ee9d2890e51bd3, Layer::UNet4, 0 },
		{ 57376, 0x7f5d33a6c12587b0, Layer::UNet5, 0 },
		{ 56280, 0xa363875501e17d22, Layer::UNet6, 0 },
		{ 57372, 0x82deeaebb53c1497, Layer::UNet7, 0 },
		{ 35316, 0xcab87d4c156b9173, Layer::UNet8, 0 },
		{ 35852, 0x1f9af5ebb3b64e33, Layer::UNet9, 0 },
		{ 28764, 0xb162cac2c4a02dad, Layer::UNet10, 0 },
		{ 3892, 0x0b7ec63a601e6fc4, Layer::FlowUp, 0 },
		{ 38704, 0x3a472f124f694e8a, Layer::Stem, 0 },
		{ 41888, 0x34de9edabd9d6241, Layer::StemLow, 0 },
		{ 41888, 0x0e500914f10bb805, Layer::StemLow, 0 },
		{ 6032, 0xd18d9634b80ffd65, Layer::Blend, 0 },
		// The same for 10-bit outputs
		{ 38888, 0x237a19e6b6f21bfc, Layer::Stem, 0 },
		{ 42068, 0xeb22e9f2b50412ad, Layer::StemLow, 0 },
		{ 42068, 0x650b97d5a03a5927, Layer::StemLow, 0 },
		{ 6108, 0x1213971ea7ad8726, Layer::Blend, 0 },
		{ 4004, 0x93ba36c35641a467, Layer::Splat, 0 },
		// What XeFG has for its U-Net where the runtime has Shader Model 6.5 or 6.4 (Windows 10's own)
		{ 29060, 0xeda91d19c73c71bf, Layer::UNetOther, 0 },
		{ 35372, 0x1f662a5e8df9e4af, Layer::UNetOther, 0 },
		{ 39976, 0x459d23a8406c86ed, Layer::UNetOther, 0 },
		{ 47748, 0x4c6d0b7c32f4a07e, Layer::UNetOther, 0 },
		{ 53336, 0x9b44d989c694d017, Layer::UNetOther, 0 },
		{ 53968, 0x121a0adb2c8c68fe, Layer::UNetOther, 0 },
		{ 53968, 0x3767d02618a879fa, Layer::UNetOther, 0 },
		{ 56472, 0x7ca6c59639112f16, Layer::UNetOther, 0 },
		{ 56476, 0x7629da4be55a0921, Layer::UNetOther, 0 },
		{ 61536, 0x5eea74baa3b8059c, Layer::UNetOther, 0 },
		{ 61536, 0x7c85efcdeb84064e, Layer::UNetOther, 0 },
		// With MFG Unlocker, in the place of 57376, 57372 and 35852 (seen on RDNA 2 with XeFG 1.3.1, the rest are XeFG's)
		{ 37760, 0xc6e8cb1ee55fda5c, Layer::UNetOther, 0 },
		{ 38104, 0x04df69845ed7e7f0, Layer::UNetOther, 0 },
		{ 38124, 0xbc13513c97dfc0e2, Layer::UNetOther, 0 },
		// Model 17's: the same but for the buffer its CM kernels take the features in
		{ 38704, 0xe5cfb545ab35dd80, Layer::Stem, 0 },
		{ 38884, 0x0d7fde1edd9732f1, Layer::Stem, 0 },
		{ 41884, 0xc4b8a68d0f8a0cec, Layer::StemLow, 0 },
		{ 41884, 0xe839142b5f2bafeb, Layer::StemLow, 0 },
		{ 42068, 0xc13490f3679c79c9, Layer::StemLow, 0 },
		{ 42068, 0x05c7b908bda8f49d, Layer::StemLow, 0 },
	};

	// XeFG's stems and the dll's for the same root signatures (shaders/XeFGStem.hlsl), which give the same bits in less
	// time. Model 17's write the features to a buffer and stay XeFG's
	struct StemShader
	{
		size_t size;
		uint64_t hash;
		std::span<const uint8_t> own;
	};

	constexpr StemShader StemShaders[] = {
		{ 38704, 0x3a472f124f694e8a, XeFGStem },
		{ 38888, 0x237a19e6b6f21bfc, XeFGStemTen }, // for 10-bit outputs
		// For depth and motion vectors smaller than the output, by the depth's direction
		{ 41888, 0x34de9edabd9d6241, XeFGStemLow },
		{ 41888, 0x0e500914f10bb805, XeFGStemLowInverted },
		{ 42068, 0xeb22e9f2b50412ad, XeFGStemLowTen },
		{ 42068, 0x650b97d5a03a5927, XeFGStemLowTenInverted },
	};

	// Whether device runs XeFGStem.hlsl and PortUNetUp's QUAD kernels. They take about a fifth and a third less time than
	// what they replace on RDNA4 (RX 9070 XT), but 18 and 40% more on RDNA2 (RX 6700M). Other GPUs keep the old ones until
	// somebody measures them there. variable, 0 or 1, decides for any GPU
	bool ForRdna4(ID3D12Device* device, const char* variable)
	{
		char setting[8]{};
		if (GetEnvironmentVariableA(variable, setting, sizeof(setting)))
			return setting[0] != '0';

		// Navi 48 and 44
		const uint32_t ids = RealVendor::PciIds(device), id = ids & 0xFFFF;
		return ids >> 16 == RealVendor::Amd && ((id >= 0x7550 && id <= 0x755F) || (id >= 0x7590 && id <= 0x759F));
	}

	// Where XeFG's root signature puts a register: root parameter and descriptor offset in its table
	struct Range
	{
		D3D12_DESCRIPTOR_RANGE_TYPE type;
		UINT base, count, space, offset;
	};

	struct Param
	{
		D3D12_ROOT_PARAMETER_TYPE type;
		UINT reg = 0, space = 0;
		std::vector<Range> ranges;
	};

	struct Shader
	{
		Layer layer;
		uint32_t clamp;
		std::vector<Param> params;
		bool separate = false; // Blend: the one for 10-bit outputs
		// Held so that no other pipeline gets its address while it's known (XeFG recreates its pipelines with its
		// context)
		ComPtr<ID3D12PipelineState> pso;
		const Known* known = nullptr;
		mutable bool blended = false; // Stem: a sharp blend of the dll's ran after it the last time (MichauVulkan.inl)
	};

	// A root argument as XeFG set it
	struct Arg
	{
		D3D12_ROOT_PARAMETER_TYPE type = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
		uint64_t value = 0; // GPU descriptor handle or virtual address
		std::vector<uint32_t> constants;
	};

	// One of XeFG's dispatches that wasn't recorded
	struct Capture
	{
		const Shader* shader = nullptr;
		ID3D12RootSignature* rootSignature = nullptr;
		ID3D12PipelineState* pso = nullptr;
		std::map<UINT, Arg> args;
		UINT groups[3]{};
	};

	using NetworkPort::Parts;

	// The layers by part: coarse flow net, refinement flow net, fusion U-Net
	constexpr uint32_t PartOf(Layer layer)
	{
		return layer <= Layer::CoarseHead ? 0 : layer <= Layer::RefineHead ? 1 : 2;
	}
	constexpr const char* PathName(Path path)
	{
		return path == Path::LinAlg ? "LinAlg" : path == Path::CooperativeMatrix ? "cooperative matrices"
			: path == Path::DotProduct ? "int8 dot products" : path == Path::Cuda ? "CUDA kernels" : "AMD intrinsics";
	}
	// The parts the port's kernels run on a path: every part on every path but None
	constexpr bool Ports(Path path, uint32_t)
	{
		return path != Path::None;
	}
	constexpr const char* PartNames[Parts] = { "coarse flow net", "refinement flow net", "fusion U-Net" };
	constexpr const char* LayerNames[] = { "CoarseIn", "CoarseDown", "CoarseConv", "CoarseHead", "RefineIn", "RefineDown",
		"RefineConv", "RefineHead", "UNet0", "UNet1", "UNet2", "UNet3", "UNet4", "UNet5", "UNet6", "UNet7", "UNet8", "UNet9",
		"UNet10", "FlowUp", "Stem", "StemLow", "Blend", "Splat", "UNetOther" };

	// Every compute pipeline XeFG created, by blob size and hash: what a part that didn't match should have found
	struct Seen
	{
		size_t size;
		uint64_t hash;
		bool known;
	};

	std::mutex lock;
	// Never destroyed, as the port below
	auto& shaders = *new std::unordered_map<ID3D12PipelineState*, Shader>;
	// XeFG's U-Net layers themselves, for pipelines of their own (RecordStockUNet). The blobs are the same on every device
	auto& stockLayers = *new std::map<Layer, std::shared_ptr<const std::vector<uint8_t>>>;
	auto& seen = *new std::vector<Seen>;
	constexpr size_t MaxSeen = 512;
	std::atomic_bool off = false;

	// XeFG's motion vector splats and the dll's padded ones for the same root signatures, which take their place on a
	// list while padSplat is set (shaders/XeFGSplatPadded.hlsl). splatLock is its own lock: the hook that reads the
	// pairs also runs for pipelines the port sets while it holds lock
	struct SplatShader
	{
		size_t size;
		uint64_t hash;
		std::span<const uint8_t> padded;
		bool cmFlows; // of the network whose flows BeginCm scales
	};

	constexpr SplatShader SplatShaders[] = {
		{ 4000, 0xde5e3e4d72bb12dc, XeFGSplatPadded, false }, // model 18
		{ 4004, 0x93ba36c35641a467, XeFGSplatPaddedInverted, false }, // and with inverted depth
		{ 4016, 0x038bee45bfe0ecb3, XeFGSplatPadded17, true },
		{ 4020, 0xda46b1d8e75e9201, XeFGSplatPadded17Inverted, true },
		{ 4008, 0x96c0a820a9ba5709, XeFGSplatPadded15, false },
		{ 4012, 0x5665548ec1526485, XeFGSplatPadded15Inverted, false },
	};

	struct Splat
	{
		ComPtr<ID3D12PipelineState> xefg, padded; // no padded one: it couldn't be created
		// XeFGFlowScale.hlsl, only with a splat of the network BeginCm is for
		ComPtr<ID3D12RootSignature> scaleRootSignature;
		ComPtr<ID3D12PipelineState> scale;
	};
	auto& splats = *new std::list<Splat>; // the entries stay where they are, a recording points to its own
	std::mutex splatLock;
	thread_local bool padSplat = false;

	// A part that didn't match runs XeFG's shaders for good, its dispatches aren't captured any more
	std::atomic_bool partOff[Parts];
	// A part whose dispatches the port's kernels took when XeFG last recorded it
	std::atomic_bool partPorted[Parts];

	// Command list methods, hooked process wide; they only do something on the list and thread XeFG records into
	using SetPipelineStateFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12PipelineState*);
	using SetRootSignatureFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, ID3D12RootSignature*);
	using SetTableFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_DESCRIPTOR_HANDLE);
	using SetConstantFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, UINT, UINT);
	using SetConstantsFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, UINT, const void*, UINT);
	using SetViewFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, D3D12_GPU_VIRTUAL_ADDRESS);
	using DispatchFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, UINT, UINT);

	// Of each command list class XeFG has recorded into
	enum Method { SetPipelineState, SetRootSignature, SetTable, SetConstant, SetConstants, SetCbv, SetSrv, SetUav,
		Dispatch, Methods };
	VtableHooks::Classes<Methods> listClasses;

	// Calls a list's original method, whichever class it is of
	template <class F, Method M> struct Original;
	template <class R, class... Args, Method M>
	struct Original<R(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, Args...), M>
	{
		using F = R(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, Args...);
		R operator()(ID3D12GraphicsCommandList* list, Args... args) const
		{
			return reinterpret_cast<F>(listClasses.Original(list, M))(list, args...);
		}
	};

	constexpr Original<SetPipelineStateFn, SetPipelineState> setPipelineState;
	constexpr Original<SetRootSignatureFn, SetRootSignature> setRootSignature;
	constexpr Original<SetTableFn, SetTable> setTable;
	constexpr Original<SetConstantFn, SetConstant> setConstant;
	constexpr Original<SetConstantsFn, SetConstants> setConstants;
	constexpr Original<SetViewFn, SetCbv> setCbv;
	constexpr Original<SetViewFn, SetSrv> setSrv;
	constexpr Original<SetViewFn, SetUav> setUav;
	constexpr Original<DispatchFn, Dispatch> dispatchRaw;
	constexpr auto barrier = BarrierHook::Record;

	struct Native; // TunedNative.inl

	// The U-Net's last layer on RDNA 3 and 4 when it can go into the composition (DeferTail in TunedNative.inl)
	struct DeferredTail
	{
		bool known = false; // this evaluation's composition can be the kernel that has both
		bool on = false;    // the layer is left out for it so far
		Overclockers::Pass both, layer;
		Overclockers::Tables tables; // the layer's
		uint64_t key = 0; // what is measured
	};

	// What XeFG set on the list it records into, from Begin to End
	struct Recording
	{
		ID3D12GraphicsCommandList* list = nullptr;
		Path path = Path::None;
		float time = 0.0f;         // the frame's interpolation time when the flows are scaled to it, 0: XeFG's nets get it
		bool allowAco = false;    // snapshot for all three networks in this recording
		uint32_t retimed = 0;      // flow nets given 0.5 instead of time so far
		ID3D12RootSignature* rootSignature = nullptr;
		ID3D12PipelineState* pso = nullptr;
		const Shader* shader = nullptr;
		std::map<UINT, Arg> args;
		std::vector<Capture> captured;

		// Sharing the flow nets between the generated frames of a pair, see PairFlows
		const void* pair = nullptr;    // the pair's key, null: not shared
		uint32_t slot = 0, slots = 1;  // the generated frame's position in its pair, 0 based, and the pair's frames
		bool reuse = false;            // the flow nets' dispatches are left out, XeFG's buffers hold the pair's flows
		bool between = false;          // inside the flow nets: after the coarse net's first dispatch, before the flow upsample
		bool left = false;             // the flow nets were left out in this evaluation
		bool scaled = false;           // the flow upsample got its scales
		uint32_t span = 0;             // dispatches of the flow nets: counted while they run, expected while left out
		std::vector<Capture> skipped;  // the dispatches left out so far, should XeFG record something else than expected

		// With XeFG's own networks (StockUNet, StockReused): what these take of them is on, the parts whose last outputs are used again
		bool stock = false, stockCoarse = false, stockRefine = false, stockDeep = false;

		bool sharp = false; // the blend is SharpBlend.hlsl's
		bool blended = false; // XeFG's blend was one the sharp one can replace
		Capture stem;       // XeFG's stem, recorded as it is: the sharp blend needs what it was bound to

		// FakeMichau's passes in Vulkan games (MichauVulkan.inl)
		bool mapped = false;     // the stem went by his motion map and stored no warps
		bool stillUi = false;    // Cleaner UI is on
		bool stillFirst = true;  // of the pair's evaluations
		bool still = false;      // and it's in this one

		// This fork's passes on native D3D12 (TunedNative.inl)
		bool own = false;         // they can take the warp and the composition
		uint64_t uiPair = 0;      // the pair of real frames for Cleaner UI, 0: off
		ID3D12Resource* uiBare[2]{}; // and the two without interface (OwnPasses)
		Native* native = nullptr; // set from the warp they took to its composition
		bool nativeHud = false;   // with Cleaner UI's passes
		bool nativeBare = false;  // the ones by the game's image without interface
		Capture ownSplat;         // XeFG's motion vector splat, when theirs ran instead (Faster splat)
		// XeFG's barriers right after the two and the U-Net, and the one of them that the next ones are after
		std::vector<D3D12_RESOURCE_BARRIER> stemBarriers, splatBarriers, tailBarriers, *after = nullptr;
		DeferredTail tail;
		ID3D12Resource* output = nullptr; // OwnPasses's

		// BeginCm's, see CmPairFlows
		bool cm = false;
		bool first = false;                         // the pair's first evaluation, with the features' pass
		const Splat* splat = nullptr;               // the pipeline set is XeFG's splat
		std::vector<ID3D12PipelineState*> before;   // of the dispatches before the splat
		ID3D12Resource* written = nullptr;          // the buffer that last went from a UAV to being read
		const Splat* passed = nullptr;              // XeFG has set up its splat
		bool pending = false;                       // which waits for the stem, with the barriers since
		Capture splatPass;
		std::vector<D3D12_RESOURCE_BARRIER> held;
		bool shareable = false;                     // the pair's other evaluations can go by this one
	};

	thread_local Recording current;
	thread_local Recording* recording = nullptr; // it, between Begin and End
	thread_local bool wroteOutput = false; // Wrote

	Recording* On(ID3D12GraphicsCommandList* list)
	{
		return recording && recording->list == list ? recording : nullptr;
	}

	// Per dispatch GPU times of XeFG's evaluations (DLSSG_TO_XEFG_PROFILE=1): a timestamp after every dispatch recorded
	// between Begin and End, XeFG's own (by blob size and hash, or the network layer it is) and the port's (by part
	// and order), and one at Begin. A timestamp is written once all work before it is done, so each interval is that
	// dispatch with the barriers and copies just before it. Averages over the evaluations of about 10 s go to the log
	namespace Profile
	{
		constexpr uint32_t Slots = 8, PerSlot = 512;

		struct Stat
		{
			double sum = 0.0;
			uint32_t count = 0;
		};

		struct Slot
		{
			bool pending = false;
			std::vector<std::string> labels; // label of stamp i, i >= 1: the interval from stamp i - 1
		};

		bool read = false, on = false, failed = false;
		ID3D12Device* device = nullptr;
		ComPtr<ID3D12QueryHeap> heap;
		ComPtr<ID3D12Resource> readback;
		uint64_t frequency = 0;
		Slot slots[Slots];
		uint32_t next = 0;
		ID3D12GraphicsCommandList* list = nullptr; // the evaluation being stamped, null: none
		Slot* open = nullptr;
		// Stats by order and label: "07 XeFG 4000B 1a2b" keeps the evaluation's sequence
		std::map<std::string, Stat> stats;
		uint32_t evaluations = 0;
		double totalSum = 0.0;
		std::chrono::steady_clock::time_point since = std::chrono::steady_clock::now();
		// XeFG's pipelines by blob size and hash, for the labels
		std::unordered_map<ID3D12PipelineState*, std::pair<size_t, uint64_t>> blobs;
		std::mutex blobLock;
		thread_local const char* part = nullptr; // the port's part being recorded
		thread_local const char* suffix = ""; // of the port's dispatch that is recorded: which kernels it's from
		thread_local uint32_t partDispatch = 0;

		bool Enabled()
		{
			// The tab's switch (DLSSG_TO_XEFG_PROFILE=1 at start), changeable while the game runs
			const bool now = Plugin::options.profile;
			if (now != on || !read)
			{
				read = true;
				on = now;
				stats.clear(), evaluations = 0, totalSum = 0.0, since = std::chrono::steady_clock::now();
				Log::Info("Profile: GPU time of every dispatch of XeFG's evaluations, averages every 10 s: {}",
					on ? "on" : "off");
			}
			return on && !failed;
		}

		void Pipeline(ID3D12PipelineState* pso, size_t size, uint64_t hash)
		{
			std::scoped_lock guard(blobLock);
			blobs[pso] = { size, hash };
		}

		std::string XeFGLabel(ID3D12PipelineState* pso, const Shader* shader)
		{
			if (shader)
				return std::format("XeFG {}", LayerNames[int(shader->layer)]);
			std::scoped_lock guard(blobLock);
			const auto it = blobs.find(pso);
			return it == blobs.end() ? std::string("XeFG ?") : std::format("XeFG {}B {:04x}", it->second.first,
				uint32_t(it->second.second & 0xffff));
		}

		bool Create(ID3D12Device* d)
		{
			device = d;
			ComPtr<ID3D12CommandQueue> queue;
			const D3D12_COMMAND_QUEUE_DESC queueDesc{ D3D12_COMMAND_LIST_TYPE_DIRECT };
			const D3D12_QUERY_HEAP_DESC heapDesc{ D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Slots * PerSlot };
			const D3D12_HEAP_PROPERTIES heapProperties{ D3D12_HEAP_TYPE_READBACK };
			const D3D12_RESOURCE_DESC bufferDesc{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, Slots * PerSlot * sizeof(uint64_t),
				1, 1, 1, DXGI_FORMAT_UNKNOWN, { 1, 0 }, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_NONE };
			if (FAILED(d->CreateCommandQueue(&queueDesc, IID_PPV_ARGS(&queue))) ||
				FAILED(queue->GetTimestampFrequency(&frequency)) || !frequency ||
				FAILED(d->CreateQueryHeap(&heapDesc, IID_PPV_ARGS(&heap))) ||
				FAILED(d->CreateCommittedResource(&heapProperties, D3D12_HEAP_FLAG_NONE, &bufferDesc,
					D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&readback))))
			{
				Log::Warn("Profile: no timestamp queries on XeFG's device, nothing is measured");
				heap.Reset();
				readback.Reset();
				return false;
			}
			return true;
		}

		void Report()
		{
			Log::Info("Profile: {} evaluations, {:.3f} ms per evaluation in all (dispatches and what is between them)",
				evaluations, totalSum / evaluations);
			for (const auto& [label, stat] : stats)
				if (stat.count * 2 >= evaluations)
					Log::Info("Profile: {:>8.1f} us  {}{}", stat.sum * 1000.0 / stat.count, label,
						stat.count != evaluations ? std::format("  (in {} of them)", stat.count) : std::string());
			stats.clear();
			evaluations = 0;
			totalSum = 0.0;
			since = std::chrono::steady_clock::now();
		}

		// The slot about to be reused was recorded Slots evaluations ago
		void Collect(uint32_t index)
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

			if (!t.front() || t.back() <= t.front())
				return;
			const double toMs = 1000.0 / double(frequency);
			if (double(t.back() - t.front()) * toMs > 1000.0)
				return;
			for (uint32_t i = 1; i < count; i++)
			{
				const double ms = t[i] >= t[i - 1] ? double(t[i] - t[i - 1]) * toMs : 0.0;
				auto& stat = stats[std::format("{:03} {}", i, slot.labels[i])];
				stat.sum += ms, stat.count++;
			}
			totalSum += double(t.back() - t.front()) * toMs;
			evaluations++;
			if (std::chrono::steady_clock::now() - since > std::chrono::seconds(10) && evaluations)
				Report();
		}

		void Stamp(ID3D12GraphicsCommandList* l, std::string label)
		{
			if (!open || l != list || open->labels.size() >= PerSlot)
				return;
			const uint32_t index = uint32_t(open - slots) * PerSlot + uint32_t(open->labels.size());
			l->EndQuery(heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, index);
			open->labels.push_back(std::move(label));
		}

		void Begin(ID3D12GraphicsCommandList* l)
		{
			if (!Enabled() || !l)
				return;
			ComPtr<ID3D12Device> d;
			if (FAILED(l->GetDevice(IID_PPV_ARGS(&d))))
				return;
			if (!heap || device != d.Get())
			{
				heap.Reset(), readback.Reset();
				for (auto& slot : slots)
					slot = {};
				stats.clear(), evaluations = 0, totalSum = 0.0;
				if (!Create(d.Get()))
				{
					failed = true;
					return;
				}
			}
			Collect(next);
			open = &slots[next];
			open->labels.clear();
			list = l;
			Stamp(l, "begin");
		}

		void End()
		{
			if (!open)
				return;
			Stamp(list, "end (after XeFG's last dispatch)");
			const uint32_t index = uint32_t(open - slots);
			list->ResolveQueryData(heap.Get(), D3D12_QUERY_TYPE_TIMESTAMP, index * PerSlot, UINT(open->labels.size()),
				readback.Get(), index * PerSlot * sizeof(uint64_t));
			open->pending = true;
			open = nullptr;
			list = nullptr;
			next = (next + 1) % Slots;
		}

		// D3D12OnVk's objects can't outlive their Vulkan device, whether or not it's being profiled by then
		void Release(ID3D12Device* d)
		{
			if (device != d)
				return;
			heap.Reset(), readback.Reset();
			for (auto& slot : slots)
				slot = {};
			device = nullptr, open = nullptr, list = nullptr;
			failed = false;
		}

		// Names the port's dispatches of a part while it lives
		struct Part
		{
			const char* previous;
			Part(const char* name) : previous(part) { part = name, partDispatch = 0; }
			~Part() { part = previous; }
		};
	} // namespace Profile

	// Every dispatch the dll records goes through here: XeFG's own and the port's, stamped while profiled
	thread_local std::string xefgLabel;

	void dispatch(ID3D12GraphicsCommandList* list, UINT x, UINT y, UINT z)
	{
		dispatchRaw(list, x, y, z);
		if (!Profile::open || list != Profile::list)
			return;
		if (Profile::part)
			Profile::Stamp(list, std::format("port {} #{:02}{} ({}x{}x{})", Profile::part, Profile::partDispatch++, Profile::suffix, x, y, z));
		else
			Profile::Stamp(list, std::format("{} ({}x{}x{})", xefgLabel.empty() ? std::string("XeFG ?") : xefgLabel, x, y,
				z));
	}

	// The port's kernels, buffers and repacked weights on one device
	constexpr uint32_t Layers = 9;      // XeFG's dispatches per ported flow net
	constexpr uint32_t UNetLayers = 12; // and of the U-Net

	struct Kernel
	{
		ComPtr<ID3D12RootSignature> rootSignature;
		ComPtr<ID3D12PipelineState> pso;
		NvCuda::Kernel cuda; // instead of the two: a kernel of shaders/PortCuda.cu
	};

	struct Tensor
	{
		ComPtr<ID3D12Resource> buffer;
		uint32_t width = 0, height = 0, channels = 0, padded = 0, rows = 0; // padded: WP, pixels per buffer row; rows
		                                                                // per channel block, halo included
	};

	// Generated frame positions of a pair with their own deep U-Net output (the most generated frames)
	constexpr uint32_t DeepSlots = 5;

	// A ported part's repacked weights and params per layer and its tensors between the layers (ups: the U-Net's up
	// layers' inputs)
	struct Part
	{
		ComPtr<ID3D12Resource> weights[UNetLayers], params[UNetLayers];
		Tensor tensors[UNetLayers], ups[UNetLayers];
		uint32_t upIdle[UNetLayers]{}, sideUpIdle[UNetLayers]{};
		Tensor deepSlots[DeepSlots]; // the U-Net's deep output per generated frame position, 3X and up
		// valarck: the U-Net at a reduced resolution (RecordUNet): layer 0's input, the last up layer's skip and the
		// last layer's output, XeFG's textures' resampled
		Tensor reduced[3];
		// The same for the side frames at 4X and up when they run at 1/2 and the rest don't (RecordUNet), so
		// that neither set's sizes alternate within a pair
		Tensor sideTensors[UNetLayers], sideUps[UNetLayers], sideReduced[3];
		bool repacked = false, logged = false;
		bool k32 = false; // the 3x3 convs' weights are repacked for 16x32x8 matrices (K32)

		// The CUDA kernels' (Path::Cuda): the convs' weights and params repacked once more for them, and their tensors,
		// which have another layout (shaders/PortCudaLayout.h). pm: the convs' outputs by layer, and after them a
		// flow net's first tensor or the copy of the U-Net's input texture; pmUps: the up layers' inputs
		ComPtr<ID3D12Resource> cudaWeights[UNetLayers], cudaParams[UNetLayers];
		Tensor pmSide[UNetLayers + 1], pmSideUps[UNetLayers];
		Tensor pm[UNetLayers + 1], pmUps[UNetLayers], pmDeep[DeepSlots]; // pmDeep: as deepSlots
		bool cudaRepacked = false;
		uint32_t cudaWaited = 0; // recordings since the port's own repack, which the CUDA kernels' reads the output of
	};

	// The 3x3 convs (PortConv*.h)
	enum class ConvKind
	{
		In224,        // 12068
		Stride2In112, // 11764
		In64,         // 20832
		Stride2In32,  // 20336
	};

	// A kernel of shaders/PortCuda.cu, created with blocks of warps * 32 threads
	struct CudaSpec
	{
		const char* name;
		uint32_t warps;
	};

	// A kernel to create: a DXIL or SPIR-V blob, or (cuda, size 0) a CUDA kernel, whose data is its CudaSpec's address
	struct Blob
	{
		const uint8_t* data;
		size_t size;
		const CudaSpec* cuda = nullptr;
	};

	template <size_t N> constexpr Blob B(const uint8_t (&blob)[N]) { return { blob, N }; }
	const uint8_t* Key(const CudaSpec& spec) { return reinterpret_cast<const uint8_t*>(&spec); }
	Blob C(const CudaSpec& spec) { return { Key(spec), 0, &spec }; }

	// The convs a CUDA kernel runs, and which one: per family of GPUs and size class, see shaders/PortCudaTuning.inc
	enum class CudaLayer : uint8_t
	{
		CoarseDown, CoarseConv, RefineDown, RefineConv, UNet0, UNet1, UNet2, UNet3, UNet4, UNet5, UNet6, UNet7, UNet8, UNet9,
		UNet10, UNet11,
	};
	enum class CudaFamily : uint8_t { Blackwell, Ampere, Turing };

	struct CudaPick
	{
		CudaFamily family;
		CudaLayer layer;
		int sizeClass;
		CudaSpec spec;
		uint32_t pl; // units a warp makes one after another
		const PortCuda::Variant* variant;
	};

	constexpr CudaPick CudaPicks[] = {
#define PICK(family, layer, size, kernel, warps, pl) \
		{ CudaFamily::family, CudaLayer::layer, size, { #kernel, warps }, pl, PortCuda::Find(#kernel) },
#include "shaders/PortCudaTuning.inc"
#undef PICK
	};
	static_assert(std::all_of(std::begin(CudaPicks), std::end(CudaPicks), [](const CudaPick& p) { return p.variant != nullptr; }),
		"PortCudaTuning.inc names a kernel PortCudaVariants.inc doesn't have");

	// The kernels around the convs
	constexpr CudaSpec CudaUp{ "up", 4 }, CudaToPm{ "to_pm", 4 }, CudaFromPm{ "from_pm", 4 }, CudaRepackW{ "repack_w", 4 },
		CudaRepackP{ "repack_p", 1 }, CudaTestFill{ "selftest_fill", 1 }, CudaTestRun{ "selftest", 1 };

	// The CUDA kernels' self-test: its launches recorded, its answer copied to where the CPU reads it, read
	enum class CudaTest { NotRun, Recorded, Copied, Passed, Failed };

	// Whether the GPU's cooperative matrices have the layout the Vulkan kernels are written for, AMD's of RDNA4
	// (PortMatrixSelfTest.comp): asked once per device, in the game's command buffer, answered some frames later
	enum class MatrixTest { NotRun, Recorded, Passed, Failed };

	// Which of the two layouts the Vulkan kernels are built for the self-test found: an invocation's accumulator
	// elements in consecutive rows (RDNA4) or in every other row (RDNA3), see shaders/PortMatrix.glsl. Rdna3Emulated:
	// the RDNA3 kernels on a GPU with the other layout, which shuffles them the elements (dev builds,
	// DLSSG_TO_XEFG_COOP_RDNA3_EMU=1)
	enum class MatrixLayout { Rdna4, Rdna3, Rdna3Emulated };

	// The U-Net's layers with fewer products (TunedProducts.h), whose kernels have XeFG's weights in them (PrepareProducts)
	struct Products
	{
		enum { Idle, Reading, Creating, Ready, Failed } state = Idle;
		ComPtr<ID3D12Resource> weights;        // the port's of those layers and their params, on their way to the CPU, mapped
		uint32_t recordings = 0;               // since they were copied
		ComPtr<ID3D12Resource> params, upload; // of each output half its scale and its bias, and what its two sums start at
		struct Layer
		{
			std::vector<std::shared_ptr<const std::vector<uint32_t>>> kernels; // SPIR-V, one per 16 outputs
			uint64_t params = 0; // where its are
		} layers[std::size(TunedProductsLayers)], acoLayers[std::size(AcoProductLayers)];
		// Keep only the packed coefficients to make a second set of templates on demand.
		std::vector<TunedProducts::Weights> acoWeights[std::size(AcoProductLayers)];
		std::shared_ptr<const std::vector<uint32_t>> acoRows;
		bool acoQueued = false, acoReady = false;
	};

	// Each timer belongs to the device's Port, including its deferred lifetime. Read back
	// asynchronously. Time only work that would be recorded anyway, never a reused pass.
	struct AcoTest
	{
		using Clock = std::chrono::steady_clock;
		// The game's first seconds have kernels and shaders still being made and the GPU's clock on its way up
		static constexpr std::chrono::seconds Settle{ 5 }, Pause{ 10 };

		Aco22::Trial trial;
		GpuTimer timer;
		Clock::time_point notBefore{};

		// Measures again, as if it had never
		void Restart()
		{
			trial.Restart();
			notBefore = Clock::now() + Settle;
		}

		bool measuring = false; // the last Begin has started an interval

		// place: the generated frame's in its pair
		unsigned Begin(ID3D12Device* device, ID3D12GraphicsCommandList* list, unsigned w, unsigned h, unsigned place,
			const char* net, const char* regular, const char* preferred, const char* alternate = nullptr,
			uint64_t radvKey = 0, bool reuse = false)
		{
			measuring = false;
			if (trial.Configure(w, h, alternate ? 3u : 2u, radvKey))
				notBefore = Clock::now() + Settle;
			if (trial.done || reuse || Plugin::options.profile || Timing::MeasureState().running || Clock::now() < notBefore)
				return trial.selected;

			uint64_t tag;
			const unsigned pick = trial.Next(tag, place);
			GpuTimer::Sample sample;
			if (!timer.BeginInterval(device, list, tag, sample))
			{
				trial.done = true;
				if (radvKey)
					Log::Info("ACO {} {}x{}: timestamps unavailable, keeping {}", net, w, h, regular);
				return trial.selected;
			}
			const unsigned series = trial.series;
			trial.Read(sample.tag, sample.ms);
			const bool again = trial.series != series;
			if (trial.done || again)
			{
				const char* choices[] = { regular, preferred, alternate };
				if (again)
					notBefore = Clock::now() + Pause;
				if (trial.pairs < Aco22::Trial::Minimum)
					Log::Info("ACO {} {}x{}: incomplete timestamps, keeping {}", net, w, h, choices[trial.selected]);
				else
					Log::Info("ACO {} {}x{}: {} matched runs, median us per pass: {} {:.2f}, {} {:.2f}{}; {} {}{}",
						net, w, h, trial.pairs, regular, trial.median[0] * 1000, preferred, trial.median[1] * 1000,
						alternate ? std::format(", {} {:.2f}", alternate, trial.median[2] * 1000) : std::string(),
						again ? "for now" : "selected", choices[trial.selected],
						!again ? std::string() : trial.confirming ?
							std::format(", {} was faster, another series has to say so too ({} of {})", choices[trial.confirming],
								trial.series, Aco22::Trial::Series) :
							std::format(", the times contradict each other, measuring again ({} of {})", trial.series,
								Aco22::Trial::Series));
				Timing::ResetWindow();
				return trial.selected;
			}
			measuring = true;
			return pick;
		}
	};

	// Times that every layer of a flow net's is compared before it's used. The whole net runs on ACO each time, and a fault in one
	// layer goes on through those after it
	constexpr uint32_t AcoRounds = 3;

	// The networks whose ACO kernels are checked on their own (aco/Check.h)
	enum AcoNet : uint32_t { AcoCoarseNet, AcoRefineNet, AcoUNetNet, AcoSideUNetNet, AcoNets };

	struct AcoChecks
	{
		Aco22::Check nets[AcoNets];

		// The piece that the GPU is still at, one at a time
		struct Flight
		{
			bool on = false, watch = false; // watch: of what is shown, after the check has passed
			uint32_t net = 0, generation = 0, layer = 0, ticket = 0, recordings = 0;
			const char* kernel = "";
			Aco22::Shape shape;
			Aco22::Window window;
			std::function<bool()> done;
		} flight;

		ComPtr<ID3D12Resource> target; // what the second kernel of a layer writes instead of its tensor
		ComPtr<ID3D12Resource> fill;   // Check::Fill's piece, then the ticket
		ComPtr<ID3D12Resource> readback; // the regular kernel's piece, ACO's, the ticket
		std::shared_ptr<Aco22::Direct> direct;
		uint64_t targetBytes = 0;
		uint32_t ticket = 0, idle = 0;
		uint32_t sinceWatched = 0; // recordings since the last piece of what is shown, of any network
		uint32_t unknown = 0; // recordings in a row that couldn't tell when the GPU is through them
	};

	struct Port
	{
		std::function<bool()> lastUse;
		uint64_t lastRecording = 0;
		ID3D12Device* device = nullptr;
		UINT increment = 0;
		std::map<const uint8_t*, Kernel> kernels; // the created ones, by blob
		ComPtr<ID3D12Resource> magic;             // the AMD intrinsics' UAV
		int quadUps = -1;                         // the up passes are PortUNetUp's QUAD ones (ForRdna4), -1: not asked yet
		ComPtr<ID3D12Resource> matrixTestOut;     // the self-test's answer, mapped
		MatrixTest matrixTest = MatrixTest::NotRun;
		MatrixLayout matrixLayout = MatrixLayout::Rdna4;
		uint32_t matrixTestFrames = 0;            // recordings since the test's
		bool shortIntegers = false;               // SPIR-V kernels with 16-bit integers may run (D3D12OnVk::ShortIntegers)
		uint32_t dotTable = 0;                    // PortDotConvs' for the device's subgroup size: 0 for 32, 1 for 64
		// Whether the coarse and the refinement net being recorded take FlowConvs' kernels
		bool fastCoarse = false, fastRefine = false;
		std::shared_ptr<Aco22::Direct> aco[18]; // refinement 64, coarse, refinement 256
		// The U-Net's layers: the side frames' apart, and by the deep output they touch, the network's own or a slot's
		std::shared_ptr<Aco22::Direct> acoUNet[2][DeepSlots + 1][UNetLayers];
		Aco22::Target acoTarget{};
		// RDNA 3's and 4's, for all three networks (aco/OverclockersDirect.h)
		std::shared_ptr<Overclockers::Pipelines> acoPipelines;
		bool refineKept = false; // the refinement net's last full run left its layer 7's output, which a reused one reads
		AcoTest coarseTest, refineTest, unetTest[2]; // independent main and reduced side-frame samples
		AcoTest composeTest; // the U-Net's last layer and the composition: apart, or in one kernel
		// The one kernel's image against the regular composition's, before it's timed and used (MeasureCompose in TunedNative.inl)
		struct ComposeCheck
		{
			ComPtr<ID3D12Resource> readback; // a piece of each
			uint64_t size = 0;               // of the frame that it's for
			uint32_t passed = 0, wait = 0, recordings = 0, looks = 0;
			bool flight = false;
			std::function<bool()> done;
		} composeCheck;
		bool composeRejected = false;
		bool composeSettling = false; // the last recording compared or timed them, or waited for it
		bool acoOn = false; // allowAco of the last recording
		AcoChecks acoChecks;
		bool acoWrong = false;  // its kernels don't write what the regular ones do here: none run on this device
		uint32_t acoBudget = 0; // objects that this recording may still make
		// For the log, since ACO was turned on: the objects made, what the driver took for them, and the nets whose first check is recorded
		struct AcoMade
		{
			uint32_t count = 0, slow = 0, nets = 0;
			double ms = 0.0, most = 0.0;
		} acoMade;
		unsigned acoRejected = 0;
		bool acoFlowRejected[2]{}; // RDNA 3 and 4: the coarse net, the refinement one
		uint64_t acoUNetRejected[2]{}; // the workload that one of the U-Net's native objects failed for: its DXIL kernels run it
		bool acoCoarse = false, newAco = false;
		bool acoFailed = false, acoUNetFailed = false, acoUpFailed = false;
		bool acoDeepReady[3]{};
		bool fastFailed = false;                  // one of TunedNetworks.h's couldn't be created, the usual ones run
		bool dxilDots = false;                    // the dot product kernels are DXIL (PortDotDxil.h), not SPIR-V
		bool llpcDots = false;                    // they are PortDotLlpc.h's, see D3D12OnVk::Llpc
		bool wave32 = false;                      // This fork's own DXIL passes in waves of 32 where they have them (TunedNative.inl)
		CudaTest cudaTest = CudaTest::NotRun;
		ComPtr<ID3D12Resource> cudaTestData, cudaTestOut, cudaTestReadback;
		uint32_t cudaTestFrames = 0;              // recordings since the test's last step
		uint32_t cudaSm = 0;                      // what the CUDA kernels the driver picked are built for: 75, 86, 89, 120
		bool earlyFailed = false;                 // a kernel that only RDNA4's second set of the AMD intrinsics has (Early)
		bool cudaFailed = false;                  // something of theirs failed: no CUDA kernels on this device anymore
		// The last launches' arguments: NVAPI is said to copy them when a launch is recorded, these outlive the command
		// list in case it doesn't
		std::deque<std::array<uint64_t, 9>> cudaArguments;
		Part coarse, refine, unet;
		Products products;
		std::vector<ComPtr<ID3D12Resource>> retired; // tensors of other sizes, maybe still in flight
		bool failed = false;                      // nothing of the dll's runs on this device
		bool networkFailed = false;               // a kernel of the network's couldn't be created: XeFG's networks run, the rest goes on
		bool constantWarpFailed = false;         // TunedNative.inl's warp for NVIDIA, the usual one goes on
		uint32_t nativeFailed = 0;                // or of TunedNative.inl's: a bit for what goes without them (NativeOption)
		bool scaleFailed = false;                 // or one that only a U-Net at a reduced resolution has: it runs at XeFG's
		bool sharpFailed = false;                 // or SharpBlend.hlsl's, for Sharper motion in a pass of its own

		// FakeMichau's motion map and Cleaner UI (MichauVulkan.inl): the pair's, once stillMade, and the middle of its images without interface
		ComPtr<ID3D12Resource> motionMap, stillUi, centreBare[2];
		uint32_t stillSize[2]{}; // the output's that stillUi is laid out for
		bool stillMade = false, centreMade = false;
		uint32_t stillTurn = 0; // which of its two states is the last pair's
		uint32_t centreFormat = 0;
		bool mapFailed = false, columnMapFailed = false, stillFailed = false, centreFailed = false; // a kernel of theirs couldn't be created
	};

	// Never destroyed: at process exit the device may be gone before static destructors run
	Port& port = *new Port;
	uint64_t recordingNumber = 0; // under lock

	// Keep a failed self-test on the Vulkan device when vkd3d-proton falls
	// back to D3D12. Release() drops the record with the wrapper, even if
	// the port moved to another device. All access is under lock.
	struct VulkanFailures { bool matrices = false, cuda = false; };
	std::map<ID3D12Device*, VulkanFailures> vulkanFailures;

	bool CudaUnavailable() { return port.cudaFailed || port.cudaTest == CudaTest::Failed; }

	uint64_t Fnv(const void* data, size_t size)
	{
		uint64_t hash = 0xCBF29CE484222325;
		for (size_t i = 0; i < size; i++)
			hash = (hash ^ static_cast<const uint8_t*>(data)[i]) * 0x100000001B3;
		return hash;
	}

	ComPtr<ID3D12Resource> CreateBuffer(uint64_t size, D3D12_HEAP_TYPE type = D3D12_HEAP_TYPE_DEFAULT)
	{
		D3D12_HEAP_PROPERTIES heap{ type };
		D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, size, 1, 1, 1, DXGI_FORMAT_UNKNOWN, { 1, 0 },
			D3D12_TEXTURE_LAYOUT_ROW_MAJOR, type == D3D12_HEAP_TYPE_DEFAULT ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS :
			D3D12_RESOURCE_FLAG_NONE };
		ComPtr<ID3D12Resource> buffer;
		// Committed resources start zeroed: the tensors' halos stay zero, the kernels never write them
		if (FAILED(port.device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, type == D3D12_HEAP_TYPE_UPLOAD ?
			D3D12_RESOURCE_STATE_GENERIC_READ : type == D3D12_HEAP_TYPE_READBACK ? D3D12_RESOURCE_STATE_COPY_DEST :
			D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&buffer))))
			return nullptr;
		buffer->SetName(L"dlssg-to-xefg network port");
		return buffer;
	}

	// The kernels a part needs are created on a worker thread; until they're all there the part runs XeFG's own shaders
	struct Job
	{
		uint64_t generation;
		ComPtr<ID3D12Device> device;
		Blob blob;
		bool wave32; // Port's
		// Products' kernels and XeFG's layers, which aren't the dll's: their root signature, and what keeps them while the job lasts
		Blob rootSignature{};
		std::shared_ptr<const void> owner{};
		bool acoProduct = false;
	};

	struct Queue
	{
		std::mutex mutex; // never held together with lock the other way round: lock, then this
		std::condition_variable wake, idle;
		std::deque<Job> jobs;
		std::set<std::pair<uint64_t, const uint8_t*>> pending; // queued or being created, by generation and blob
		std::atomic_uint32_t total = 0, done = 0;              // of the work since the queue was last empty
		bool started = false;
		bool busy = false; // the worker holds a job
		ID3D12Device* device = nullptr; // that job's
	};

	// Never destroyed, the worker waits on it for the life of the process
	Queue& queue = *new Queue;
	// Counts the port's devices: a job of an older one is dropped instead of written into the port
	std::atomic_uint64_t generation = 0;

	// Set while this thread creates one of the port's own pipelines, which OnPipeline then leaves alone
	thread_local bool creatingKernel = false;

	// valarck: one of TunedNative.inl's kernels couldn't be created, which leaves the port alone. What it leaves off, null: not one of them
	const char* NativeKernelFailed(const uint8_t* blob);
	const char* MichauKernelFailed(const uint8_t* blob); // or one of MichauVulkan.inl's
	bool EarlyKernelFailed(const uint8_t* blob); // or one of the AMD intrinsics' second set's
	bool FastKernelFailed(const uint8_t* blob); // or one of TunedNetworks.h's
	bool ScaleKernelFailed(const uint8_t* blob); // or one of the U-Net's at a reduced resolution
	std::vector<Blob> NativeVersions(const Job& job); // of one of them, in the order they're tried
	std::string NativeName(const uint8_t* blob); // empty: not one of them
	uint32_t NativeRootWords(const uint8_t* blob); // of its root signature, 0: not one of them

	// The module that a function is in, and the ones that it goes to if it's detoured, each once
	std::string ModulesOf(const void* function)
	{
		std::string names, last;
		for (int i = 0; i < 5; i++)
		{
			HMODULE module = nullptr;
			if (GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
				static_cast<LPCWSTR>(function), &module))
			{
				const auto file = ModulePath(module).filename().u8string();
				if (const std::string name(file.begin(), file.end()); name != last)
					names += (names.empty() ? "" : " -> ") + name, last = name;
			}
			// jmp to an offset, or to an address that is at one
			const auto* code = static_cast<const uint8_t*>(function);
			int32_t offset;
			if (code[0] == 0xE9)
				memcpy(&offset, code + 1, 4), function = code + 5 + offset;
			else if (code[0] == 0xFF && code[1] == 0x25)
				memcpy(&offset, code + 2, 4), memcpy(&function, code + 6 + offset, sizeof(function));
			else
				break;
		}
		return names.empty() ? "none" : names;
	}

	std::string DriverVersion(ID3D12Device* device)
	{
		ComPtr<IDXGIFactory4> factory;
		ComPtr<IDXGIAdapter> adapter;
		LARGE_INTEGER driver{};
		if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) && SUCCEEDED(factory->EnumAdapterByLuid(device->GetAdapterLuid(),
			IID_PPV_ARGS(&adapter))))
			adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &driver);
		return std::format("{}.{}.{}.{}", HIWORD(driver.HighPart), LOWORD(driver.HighPart), HIWORD(driver.LowPart), LOWORD(driver.LowPart));
	}

	// What a kernel that can't be created may be due to, for the log: D3D12's runtime, the highest Shader Model, the driver, and what the
	// device and the two calls are of, since something else's may be hooked in
	std::string Runtime(ID3D12Device* device)
	{
		const HMODULE core = GetModuleHandleW(L"D3D12Core.dll");
		const auto* sdk = core ? reinterpret_cast<const UINT*>(GetProcAddress(core, "D3D12SDKVersion")) : nullptr;
		uint32_t highest = 0;
		for (uint32_t model = 0x6A; model >= 0x60 && !highest; model--) // a runtime that doesn't know one refuses the question
			if (D3D12_FEATURE_DATA_SHADER_MODEL data{ D3D_SHADER_MODEL(model) }; SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL,
				&data, sizeof(data))))
				highest = data.HighestShaderModel;

		const auto path = core ? ModulePath(core).u8string() : std::u8string(u8"Windows"); // string() throws for what the code page lacks
		const auto* functions = *reinterpret_cast<const void* const* const*>(device);
		return std::format("D3D12 runtime {} from {}, Shader Model {}.{}, driver {}, device of {}, CreateRootSignature of {}, "
			"CreateComputePipelineState of {}", sdk ? std::to_string(*sdk) : "unknown",
			std::string(path.begin(), path.end()), highest >> 4, highest & 15, DriverVersion(device), ModulesOf(functions), ModulesOf(functions[16]), ModulesOf(functions[11]));
	}

	// start: of what it was creating when it failed, the root signature or, if there's one, the pipeline
	HRESULT CreateKernel(const Job& job, const Blob& blob, Kernel& kernel, std::chrono::steady_clock::time_point& start)
	{
		start = std::chrono::steady_clock::now();
		const uint8_t* const data = blob.data;
		const size_t size = blob.size;
		// DXIL carries its root signature, the SPIR-V kernels' are apart
		Blob rootSignature = job.owner ? job.rootSignature : blob;
		const auto find = [&](std::span<const PortCoopKernel> kernels)
			{
				for (const auto& k : kernels)
					if (k.blob == data)
						rootSignature = { k.rootSignature, k.size };
			};
		find(PortCoopKernels);
		find(PortCoopRdna3Kernels);
		find(PortDotKernels);
		find(PortDotLlpcKernels);
		find(TunedUNetScaleKernels);
		find(TunedUNetWmmaKernels);
		find(TunedUNetFastKernels);
		find(TunedNetworkKernels);
		find(AcoKernels);
		find(AcoDeepKernels);
		if (data == AcoUp)
			rootSignature = { PortCoopRootSignature5, sizeof(PortCoopRootSignature5) };
#ifdef WMMA_EMULATION
		find(PortCoopRdna3EmuKernels);
#endif

		if (const HRESULT result = job.device->CreateRootSignature(0, rootSignature.data, rootSignature.size,
			IID_PPV_ARGS(&kernel.rootSignature)); FAILED(result))
			return result;

		start = std::chrono::steady_clock::now();
		D3D12_COMPUTE_PIPELINE_STATE_DESC desc{ kernel.rootSignature.Get(), { data, size } };
		creatingKernel = true;
		const HRESULT result = job.device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&kernel.pso));
		creatingKernel = false;
		return result;
	}

	bool CreateKernel(const Job& job, Kernel& kernel)
	{
		if (job.blob.cuda)
		{
			kernel.cuda = NvCuda::Create(job.device.Get(), job.blob.cuda->name, job.blob.cuda->warps * 32);
			return bool(kernel.cuda);
		}

		const auto versions = NativeVersions(job);
		// Each one twice, for what only fails once
		for (size_t i = 0; i < versions.size() * 2; i++)
		{
			const Blob& version = versions[i / 2];
			std::chrono::steady_clock::time_point start;
			const HRESULT result = CreateKernel(job, version, kernel, start);
			auto name = NativeName(version.data);
			if (name.empty())
				name = "a kernel of the network's";
			if (SUCCEEDED(result))
			{
				if (i)
					Log::Info("Network port: {} could be created{}", name, i % 2 ? " the second time" : "");
				return true;
			}
			// What failed and not whose fault it is: the runtime, a layer that is hooked in or the driver
			const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
			const HRESULT removed = D3D12OnVk::IsDevice(job.device.Get()) ? S_OK : job.device->GetDeviceRemovedReason();
			const uint32_t words = NativeRootWords(version.data);
			Log::Warn("Network port: couldn't create {}, {} bytes{}, at its {}: {:08X} after {:.2f} ms, device {:08X}{}", name, version.size,
				words ? std::format(", a root signature of {} DWORDs", words) : "", kernel.rootSignature ? "pipeline" : "root signature",
				uint32_t(result), ms, uint32_t(removed),
				FAILED(removed) || i + 1 == versions.size() * 2 ? "" : i % 2 ? ". Trying " + NativeName(versions[i / 2 + 1].data) : ". Trying again");
			kernel = {};
			if (FAILED(removed))
				break;
			if (i % 2 == 0)
				Sleep(20);
		}
		return false;
	}

	void Work()
	{
		std::chrono::steady_clock::time_point started;
		uint32_t created = 0, failed = 0;

		for (;;)
		{
			Job job;
			{
				std::unique_lock guard(queue.mutex);
				queue.wake.wait(guard, [] { return !queue.jobs.empty(); });
				job = std::move(queue.jobs.front());
				queue.jobs.pop_front();
				queue.busy = true;
				queue.device = job.device.Get();
			}

			const bool stale = job.generation != generation;
			Kernel kernel;
			bool ok = true;
			if (!stale)
			{
				if (!created && !failed)
					started = std::chrono::steady_clock::now();
				ok = CreateKernel(job, kernel);
				created += ok, failed += !ok;
			}
			// Not a kernel that can't be created: the port has to wait for another device, and nothing is left off on that one
			const bool removed = !ok && !stale && !D3D12OnVk::IsDevice(job.device.Get()) && FAILED(job.device->GetDeviceRemovedReason());

			bool aco = false, acoUNet = false, acoUp = false, acoRows = false, matrixTestFailed = false;
			bool early = false; // one of the AMD intrinsics' second set failed
			bool faster = false, sharp = false, scale = false; // one of TunedNetworks.h's failed, SharpBlend.hlsl's, or a reduced U-Net's
			const char* native = nullptr; // or one of TunedNative.inl's
			{
				std::scoped_lock guard(lock);
				if (job.generation == generation)
				{
					if (ok)
						port.kernels[job.blob.data] = std::move(kernel);
					// Only the CUDA path goes without its kernels, the others' still work
					else if (job.blob.cuda)
						port.cudaFailed = true;
					else if (removed)
						port.failed = true;
					else if (job.blob.data == B(PortMatrixSelfTest).data)
					{
						port.matrixTest = MatrixTest::Failed;
						matrixTestFailed = true;
					}
					else if (job.blob.data == AcoUp)
						acoUp = port.acoUpFailed = true;
					else if (ScaleKernelFailed(job.blob.data))
						scale = true;
					else if (job.acoProduct && job.owner == port.products.acoRows)
						acoRows = true;
					else if (job.acoProduct || std::ranges::any_of(AcoDeepKernels, [&](const auto& k) { return k.blob == job.blob.data; }))
					{
						acoUNet = port.acoUNetFailed = true;
						Plugin::acoUNetFailed = true;
					}
					else if (job.owner)
						port.products.state = Products::Failed;
					else if (NetworkPort::AcoKernel(job.blob.data))
					{
						aco = port.acoFailed = true;
						Plugin::acoStatus = 4;
					}
					else if (FastKernelFailed(job.blob.data))
						faster = true;
					else if (EarlyKernelFailed(job.blob.data))
						early = true;
					else if (job.blob.data == B(SharpBlend).data || job.blob.data == B(SharpBlendHalf).data)
						sharp = port.sharpFailed = true;
					else if (!(native = MichauKernelFailed(job.blob.data)) && !(native = NativeKernelFailed(job.blob.data)))
						port.networkFailed = true;
				}
			}

			if (removed)
				Log::Error("Network port: the device was removed while creating a kernel");
			else if (!ok && !stale && job.blob.cuda)
				Log::Error("Network port: creating a CUDA kernel failed, the CUDA kernels stay off");
			else if (scale)
				Log::Error("Network port: creating a kernel of the U-Net at a reduced resolution failed, it runs at XeFG's");
			else if (acoUp)
				Log::Warn("ACO RDNA2: packed upsample unavailable, keeping the original upsample");
			else if (matrixTestFailed)
				Log::Warn("Network port: matrix self-test kernel unavailable, keeping the other variants");
			else if (acoRows)
				Log::Warn("ACO RDNA2: row loop unavailable, keeping the original last layer");
			else if (acoUNet)
				Log::Warn("ACO RDNA2: U-Net kernel failed, using standard U-Net kernels");
			else if (!ok && !stale && job.owner)
				Log::Warn("Network port: creating a kernel with fewer products failed, the ones that read the weights run");
			else if (aco)
				Log::Warn("ACO RDNA2: kernel creation failed, using the normal flow kernels");
			else if (faster)
				Log::Warn("Network port: creating one of the faster networks' kernels failed, the usual ones run");
			else if (early)
				Log::Warn("Network port: creating one of RDNA4's kernels with early loads failed, the first set runs");
			else if (sharp)
				Log::Error("Sharp blend: its shader can't be created here, XeFG's own blend runs where it isn't in the dll's composition");
			else if (native)
				Log::Error("{}: off, its shaders can't be created here. The rest goes on", native);
			else if (!ok && !stale)
				Log::Error("Network port: creating a kernel failed, XeFG's networks run");

			// Nothing of the job's device is held once the worker is idle (Release waits for that)
			job.device.Reset();
			kernel = {};

			bool drained;
			{
				std::scoped_lock guard(queue.mutex);
				queue.pending.erase({ job.generation, job.blob.data });
				queue.done++;
				if (drained = queue.jobs.empty())
					queue.total = queue.done = 0;
				queue.busy = false;
			}
			queue.idle.notify_all();

			if (drained && (created || failed))
			{
				const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
				Log::Info("Network port: {} kernels created in {:.0f} ms{}", created, ms, failed ? std::format(", {} couldn't be", failed) : "");
				created = failed = 0;
			}
		}
	}

	// Queues the kernels that aren't queued yet, with lock held. False: no worker
	bool Enqueue(std::vector<Job> jobs)
	{
		std::scoped_lock guard(queue.mutex);
		if (!queue.started)
		{
			try
			{
				std::thread(Work).detach();
			}
			catch (const std::exception&)
			{
				return false;
			}
			queue.started = true;
			// The worker runs dll code, which must stay mapped for as long as it does
			PinThisModule();
		}

		for (auto& job : jobs)
			if (queue.pending.insert({ job.generation, job.blob.data }).second)
			{
				queue.jobs.push_back(std::move(job));
				queue.total++;
			}
		queue.wake.notify_one();
		return true;
	}

	// The kernels are all created. The ones that aren't are queued, with lock held
	bool Ready(ID3D12Device* device, std::span<const Blob> blobs)
	{
		std::vector<Job> missing;
		for (const auto& blob : blobs)
			if (!port.kernels.contains(blob.data))
				missing.push_back({ generation, device, blob, port.wave32 });

		if (missing.empty())
			return true;

		if (!Enqueue(std::move(missing)))
		{
			Log::Error("Network port: starting its worker thread failed, XeFG's shaders run");
			port.failed = true;
		}
		return false;
	}

	bool Ready(ID3D12Device* device, std::initializer_list<Blob> blobs)
	{
		return Ready(device, std::span<const Blob>(blobs.begin(), blobs.size()));
	}

	const Kernel& K(const uint8_t* blob) { return port.kernels.at(blob); }

	// Size classes of the 3x3 convs by tensor width: 1/64 (coarse net) and 1/16 (refinement net) of about 1080p,
	// 1440p, 4K
	int CoarseSizeClass(uint32_t width) { return width <= 32 ? 0 : width <= 48 ? 1 : 2; }
	int RefineSizeClass(uint32_t width) { return width <= 128 ? 0 : width <= 192 ? 1 : 2; }
	// and of the U-Net by the pixels of its half-resolution input (1080p: 518400, 1440p: 921600, 4K: 2073600)
	int UNetSizeClass(uint32_t width, uint32_t height)
	{
		const uint64_t pixels = uint64_t(width) * height;
		return pixels <= 700000 ? 0 : pixels <= 1500000 ? 1 : 2;
	}

	// The dot product kernels have no MT and NT but OC, PX and LANES (PortConvDot.comp)
	struct ConvConfig
	{
		uint32_t MT, NT, WAVES, KSPLIT;
		uint32_t OC = 0, PX = 0, LANES = 0;
		bool channelsFirst = false;
	};

	// Under the recording lock. Freeze the choice for all six dispatches, including their grid dimensions.
	// Until the background compiler has finished, run the original kernel for this net.
	const AcoFlow* PickAco(ID3D12Device* device, Path path, int index)
	{
		if (!Plugin::options.fastNetworks || path != Path::DotProduct || port.acoFailed || !D3D12OnVk::Rdna2Aco(device))
			return nullptr;
		const auto& flow = AcoFlows[index];
		return Ready(device, { { flow.conv.blob, flow.conv.size } }) ? &flow : nullptr;
	}

	ConvConfig AcoConfig(const AcoFlow& flow)
	{
		const auto& c = flow.conv;
		return { 0, 0, c.WAVES, c.KSPLIT, c.OC, c.PX, c.LANES, flow.channelsFirst };
	}

	// The cooperative matrix kernels of the layout the self-test found
	const PortCoopConv& CoopConv(ConvKind kind, int sizeClass)
	{
		switch (port.matrixLayout)
		{
		case MatrixLayout::Rdna3:
			return PortCoopRdna3Convs[int(kind)][sizeClass];
#ifdef WMMA_EMULATION
		case MatrixLayout::Rdna3Emulated:
			return PortCoopRdna3EmuConvs[int(kind)][sizeClass];
#endif
		default:
			return PortCoopConvs[int(kind)][sizeClass];
		}
	}

	Blob CoopRefineIn()
	{
		switch (port.matrixLayout)
		{
		case MatrixLayout::Rdna3:
			return B(PortRefineInCoopRdna3);
#ifdef WMMA_EMULATION
		case MatrixLayout::Rdna3Emulated:
			return B(PortRefineInCoopRdna3Emu);
#endif
		default:
			return B(PortRefineInCoop);
		}
	}

	// Whether the kernels of TunedNetworks.h run, which write the same bytes at any size: SPIR-V, in subgroups of 32, and on D3D12 as
	// DXIL, only on RDNA2: their groups are the ones that won there. The matrix paths have their own kernels, which need none of this.
	// Not with AMD's own Vulkan driver, which has FakeMichau's for its compiler (PortDotLlpc.h)
	bool FastNetworks()
	{
		return Plugin::options.fastNetworks && !port.dotTable && !port.llpcDots && !port.fastFailed && (!port.dxilDots || port.wave32);
	}

	// And the U-Net's among them, or those with fewer products. As SPIR-V some of both take 16-bit integers, the flow nets' don't
	bool FastUNet() { return FastNetworks() && (port.dxilDots || port.shortIntegers); }

	// The flow nets' convs of TunedNetworks.h: the coarse one's Stride2In112, the refinement one's Stride2In32 and In64
	std::span<const PortDotConv, 3> FlowConvs()
	{
		return port.dxilDots ? TunedFlowDxilConvs : TunedFlowConvs;
	}

	// And its layers of the U-Net
	std::span<const TunedUNetLayer> FastLayers()
	{
		return port.dxilDots ? TunedUNetDxilLayers : TunedUNetLayers;
	}

	// With lock held
	bool FastKernelFailed(const uint8_t* blob)
	{
		if (std::ranges::none_of(FlowConvs(), [&](const auto& conv) { return conv.blob == blob; }) &&
			std::ranges::none_of(FastLayers(), [&](const auto& layer) { return layer.variant.blob == blob; }))
			return false;
		port.fastFailed = true;
		return true;
	}

	bool ScaleKernelFailed(const uint8_t* blob)
	{
		bool scale = blob == PortCudaHalfIn || blob == PortCudaHalfOut;
		for (const Blob& own : { B(TunedUNetDownDxil), B(TunedUNetUpscaleDxil), B(TunedUNetDown), B(TunedUNetUpscale), B(TunedDownSingle), B(TunedLastSingle),
			B(TunedUNetFirstAgs), B(TunedUNetFirstRdna3), B(TunedUNetFirstCoop), B(TunedUNetFirstCoopRdna3) })
			scale |= own.data == blob;
		for (const auto* tables : { &TunedUNetScaleLayers, &TunedUNetScaleDxilLayers })
			for (const auto& table : *tables)
				for (const auto& layer : table)
					scale |= layer.first.blob == blob || layer.last.blob == blob;
		for (const Blob& own : { B(TunedUNetStockDownDxil), B(TunedUNetStockEdgeDxil), B(TunedUNetStockUpscaleDxil) })
			scale |= own.data == blob;
		for (const auto& [layer, own] : stockLayers)
			scale |= own->data() == blob;
		port.scaleFailed |= scale;
		return scale;
	}

	const PortDotConv& DotConv(ConvKind kind, int sizeClass)
	{
		if (port.fastCoarse && kind == ConvKind::Stride2In112)
			return FlowConvs()[0];
		if (port.fastRefine && kind == ConvKind::Stride2In32)
			return FlowConvs()[1];
		if (port.fastRefine && kind == ConvKind::In64)
			return FlowConvs()[2];
		if (port.llpcDots)
			return PortDotLlpcConvs[int(kind)][sizeClass];
		return (port.dxilDots ? PortDotDxilConvs : PortDotConvs)[port.dotTable][int(kind)][sizeClass];
	}

	// Whether path's kernels are LinAlg's for 16x32x8 matrices, which take the 3x3 convs' weights in 16x32 tiles
	// (shaders/PortLinAlg.hlsli)
	bool K32(Path path)
	{
		return path == Path::LinAlg && WaveMatrix::LinAlg() != WaveMatrix::LinAlgShape::M16K16N16;
	}

	// As build.py compiles them
	ConvConfig Config(Path path, ConvKind kind, int sizeClass)
	{
		if (path == Path::CooperativeMatrix)
		{
			const auto& conv = CoopConv(kind, sizeClass);
			return { conv.MT, conv.NT, conv.WAVES, conv.KSPLIT };
		}
		if (path == Path::DotProduct)
		{
			const auto& conv = DotConv(kind, sizeClass);
			return { 0, 0, conv.WAVES, conv.KSPLIT, conv.OC, conv.PX, conv.LANES };
		}

		if (K32(path))
		{
			// [tuning][In224, Stride2In112, In64, Stride2In32][size class], build.py's k32_convs
			constexpr ConvConfig k32[2][4][3] = { {
				{ { 2, 2, 6, 3 }, { 1, 2, 8, 1 }, { 4, 2, 2, 1 } }, { { 2, 2, 6, 3 }, { 1, 2, 4, 1 }, { 4, 2, 2, 1 } },
				{ { 4, 2, 2, 1 }, { 2, 2, 4, 1 }, { 2, 4, 1, 1 } }, { { 2, 2, 1, 1 }, { 2, 2, 1, 1 }, { 2, 2, 1, 1 } }
				}, {
				{ { 2, 2, 3, 3 }, { 2, 2, 6, 3 }, { 2, 2, 3, 3 } }, { { 2, 2, 3, 3 }, { 1, 2, 6, 3 }, { 2, 2, 3, 3 } },
				{ { 2, 1, 8, 1 }, { 2, 2, 1, 1 }, { 4, 2, 1, 1 } }, { { 1, 2, 4, 1 }, { 1, 2, 1, 1 }, { 2, 4, 1, 1 } }
				} };
			return k32[int(WaveMatrix::Tuning())][int(kind)][sizeClass];
		}

		const bool linAlg = path == Path::LinAlg;
		if (kind == ConvKind::In224 || kind == ConvKind::Stride2In112)
		{
			constexpr ConvConfig configs[3] = { { 2, 2, 6, 3 }, { 1, 2, 4, 1 }, { 2, 2, 8, 1 } };
			return sizeClass == 2 && linAlg ? ConvConfig{ 2, 2, 2, 1 } : configs[sizeClass];
		}
		constexpr ConvConfig stride2In32[2][3] = { { { 2, 1, 2, 1 }, { 2, 2, 2, 1 }, { 1, 4, 2, 1 } },
			{ { 1, 2, 2, 1 }, { 2, 2, 2, 1 }, { 1, 2, 2, 1 } } };
		constexpr ConvConfig in64[2][3] = { { { 2, 1, 2, 1 }, { 2, 2, 2, 1 }, { 2, 2, 2, 1 } },
			{ { 2, 1, 2, 1 }, { 1, 2, 4, 1 }, { 1, 2, 2, 1 } } };
		return (kind == ConvKind::In64 ? in64 : stride2In32)[linAlg][sizeClass];
	}

	// early: see Early
	Blob ConvBlob(Path path, ConvKind kind, int sizeClass, bool early)
	{
#define PORT_CONV(prefix, layer) \
	{ { prefix##layer##Small, sizeof(prefix##layer##Small) }, { prefix##layer##Medium, sizeof(prefix##layer##Medium) }, \
	  { prefix##layer##Large, sizeof(prefix##layer##Large) } }
		static constexpr Blob ags[4][3] = { PORT_CONV(PortConvAgs, In224), PORT_CONV(PortConvAgs, Stride2In112),
			PORT_CONV(PortConvAgs, In64), PORT_CONV(PortConvAgs, Stride2In32) };
		static constexpr Blob agsEarly[4][3] = { PORT_CONV(PortConvAgsEarly, In224), PORT_CONV(PortConvAgsEarly, Stride2In112),
			PORT_CONV(PortConvAgsEarly, In64), PORT_CONV(PortConvAgsEarly, Stride2In32) };
		static constexpr Blob linAlg[4][3] = { PORT_CONV(PortConvLinAlg, In224), PORT_CONV(PortConvLinAlg, Stride2In112),
			PORT_CONV(PortConvLinAlg, In64), PORT_CONV(PortConvLinAlg, Stride2In32) };
		static constexpr Blob linAlgK32[2][4][3] = { { PORT_CONV(PortConvLinAlgK32, In224),
			PORT_CONV(PortConvLinAlgK32, Stride2In112), PORT_CONV(PortConvLinAlgK32, In64),
			PORT_CONV(PortConvLinAlgK32, Stride2In32) }, { PORT_CONV(PortConvLinAlgK32Rtx50, In224),
			PORT_CONV(PortConvLinAlgK32Rtx50, Stride2In112), PORT_CONV(PortConvLinAlgK32Rtx50, In64),
			PORT_CONV(PortConvLinAlgK32Rtx50, Stride2In32) } };
		static constexpr Blob rdna3[4][3] = { PORT_CONV(PortConvRdna3, In224), PORT_CONV(PortConvRdna3, Stride2In112),
			PORT_CONV(PortConvRdna3, In64), PORT_CONV(PortConvRdna3, Stride2In32) };
#ifdef WMMA_EMULATION
		static constexpr Blob rdna3Emu[4][3] = { PORT_CONV(PortConvRdna3Emu, In224),
			PORT_CONV(PortConvRdna3Emu, Stride2In112), PORT_CONV(PortConvRdna3Emu, In64),
			PORT_CONV(PortConvRdna3Emu, Stride2In32) };
		static constexpr Blob linAlgK32Emu[2][4][3] = { { PORT_CONV(PortConvLinAlgK32Emu, In224),
			PORT_CONV(PortConvLinAlgK32Emu, Stride2In112), PORT_CONV(PortConvLinAlgK32Emu, In64),
			PORT_CONV(PortConvLinAlgK32Emu, Stride2In32) }, { PORT_CONV(PortConvLinAlgK32EmuRtx50, In224),
			PORT_CONV(PortConvLinAlgK32EmuRtx50, Stride2In112), PORT_CONV(PortConvLinAlgK32EmuRtx50, In64),
			PORT_CONV(PortConvLinAlgK32EmuRtx50, Stride2In32) } };
#endif
#undef PORT_CONV
		if (path == Path::LinAlg)
		{
			switch (WaveMatrix::LinAlg())
			{
			case WaveMatrix::LinAlgShape::M16K32N8:
				return linAlgK32[int(WaveMatrix::Tuning())][int(kind)][sizeClass];
#ifdef WMMA_EMULATION
			case WaveMatrix::LinAlgShape::M16K32N8Emulated:
				return linAlgK32Emu[int(WaveMatrix::Tuning())][int(kind)][sizeClass];
#endif
			default:
				return linAlg[int(kind)][sizeClass];
			}
		}
		if (path == Path::CooperativeMatrix)
			return { CoopConv(kind, sizeClass).blob, CoopConv(kind, sizeClass).size };
		if (path == Path::DotProduct)
			return { DotConv(kind, sizeClass).blob, DotConv(kind, sizeClass).size };
		switch (WaveMatrix::Layout())
		{
		case WaveMatrix::AmdLayout::Rdna3:
			return rdna3[int(kind)][sizeClass];
#ifdef WMMA_EMULATION
		case WaveMatrix::AmdLayout::Rdna3Emulated:
			return rdna3Emu[int(kind)][sizeClass];
#endif
		default:
			return ags[int(kind)][sizeClass];
		}
	}

	// LinAlg's refinement input kernel for the matrices found
	Blob LinAlgRefineIn()
	{
		switch (WaveMatrix::LinAlg())
		{
		case WaveMatrix::LinAlgShape::M16K32N8:
			return B(PortRefineInLinAlgK32);
#ifdef WMMA_EMULATION
		case WaveMatrix::LinAlgShape::M16K32N8Emulated:
			return B(PortRefineInLinAlgK32Emu);
#endif
		default:
			return B(PortRefineInLinAlg);
		}
	}

	// The AMD intrinsics' refinement input kernel for the register layout found
	Blob RefineInBlob()
	{
		switch (WaveMatrix::Layout())
		{
		case WaveMatrix::AmdLayout::Rdna3:
			return B(PortRefineInRdna3);
#ifdef WMMA_EMULATION
		case WaveMatrix::AmdLayout::Rdna3Emulated:
			return B(PortRefineInRdna3Emu);
#endif
		default:
			return B(PortRefineInAgs);
		}
	}

	// The U-Net's kernels per size class and layer
	const PortUNetVariant (*UNetVariants(Path path, bool early))[12]
	{
		if (path == Path::LinAlg)
		{
			switch (WaveMatrix::LinAlg())
			{
			case WaveMatrix::LinAlgShape::M16K32N8:
				return WaveMatrix::Tuning() == WaveMatrix::LinAlgTuning::Rtx50 ? PortUNetLinAlgK32Rtx50Layers :
					PortUNetLinAlgK32Layers;
#ifdef WMMA_EMULATION
			case WaveMatrix::LinAlgShape::M16K32N8Emulated:
				return WaveMatrix::Tuning() == WaveMatrix::LinAlgTuning::Rtx50 ? PortUNetLinAlgK32EmuRtx50Layers :
					PortUNetLinAlgK32EmuLayers;
#endif
			default:
				return PortUNetLinAlgLayers;
			}
		}
		if (path == Path::CooperativeMatrix)
		{
			switch (port.matrixLayout)
			{
			case MatrixLayout::Rdna3:
				return PortUNetCoopRdna3Layers;
#ifdef WMMA_EMULATION
			case MatrixLayout::Rdna3Emulated:
				return PortUNetCoopRdna3EmuLayers;
#endif
			default:
				return PortUNetCoopLayers;
			}
		}

		switch (WaveMatrix::Layout())
		{
		case WaveMatrix::AmdLayout::Rdna3:
			return PortUNetRdna3Layers;
#ifdef WMMA_EMULATION
		case WaveMatrix::AmdLayout::Rdna3Emulated:
			return PortUNetRdna3EmuLayers;
#endif
		default:
			return early ? PortUNetAgsEarlyLayers : PortUNetAgsLayers;
		}
	}

	// The U-Net's first layer on the port's tensor, for one at 1/2 on wave matrices. No blob: this path or layout has none, it stays at
	// XeFG's size
	PortUNetVariant UNetFirst(Path path)
	{
		// The tiles that build_unet_wmma.py compiles
		const auto variant = [](const Blob& blob) { return PortUNetVariant{ blob.data, blob.size, 2, 1, 2, false }; };
		if (path == Path::CooperativeMatrix)
			return port.matrixLayout == MatrixLayout::Rdna4 ? variant(B(TunedUNetFirstCoop)) :
				port.matrixLayout == MatrixLayout::Rdna3 ? variant(B(TunedUNetFirstCoopRdna3)) : PortUNetVariant{};
		if (path == Path::AmdIntrinsics)
			return WaveMatrix::Layout() == WaveMatrix::AmdLayout::Rdna4 ? variant(B(TunedUNetFirstAgs)) :
				WaveMatrix::Layout() == WaveMatrix::AmdLayout::Rdna3 ? variant(B(TunedUNetFirstRdna3)) : PortUNetVariant{};
		return {};
	}

	// Whether the AMD intrinsics' kernels are FakeMichau's second set for RDNA4 (his build 33), which waits less for memory: 2.5 and 2.8% less
	// GPU time in two tests on an RX 9070 XT with Windows at 4K 2X. The other layouts have one set. DLSSG_TO_XEFG_EARLY_LOADS=0 brings the
	// first back, and so does a kernel of the second that couldn't be created. With lock held
	bool Early(Path path)
	{
		static const bool wanted = []
			{
				char setting[8]{};
				return !GetEnvironmentVariableA("DLSSG_TO_XEFG_EARLY_LOADS", setting, sizeof(setting)) || setting[0] != '0';
			}();
		return wanted && path == Path::AmdIntrinsics && !port.earlyFailed && WaveMatrix::Layout() == WaveMatrix::AmdLayout::Rdna4;
	}

	// One that only the second set has couldn't be created
	bool EarlyKernelFailed(const uint8_t* blob)
	{
		bool early = blob == PortConvAgsEarlyStride2In112Small || blob == PortConvAgsEarlyStride2In112Medium ||
			blob == PortConvAgsEarlyStride2In32Large;
		for (int size = 0; size < 3 && !early; size++)
			for (int layer = 0; layer < 12 && !early; layer++)
				early = blob == PortUNetAgsEarlyLayers[size][layer].blob && blob != PortUNetAgsLayers[size][layer].blob;
		if (early)
			port.earlyFailed = true;
		return early;
	}

	// PortUNetConvDot.comp's (and .hlsl's) groups along x for outW x outH output pixels (its header comment)
	uint32_t UNetDotGroups(const PortUNetDotVariant& v, uint32_t outW, uint32_t outH)
	{
		const auto up = [](uint32_t a, uint32_t b) { return (a + b - 1) / b; };
		const uint32_t threads = v.LANES * v.WAVES / (v.OSPLIT * v.BSPLIT);
		if (v.TW)
		{
			const uint32_t tileW = v.patch ? v.TW * v.PX : v.TW, tileH = v.patch ? threads / v.TW : threads * v.PX / v.TW;
			return up(outW, tileW) * up(outH, tileH);
		}
		return v.patch ? up(up(outW, v.PX) * outH, threads) : up(outW * outH, threads * v.PX);
	}

	// Moves the port to a device. Its kernels come from the worker as they're needed (Ready)
	bool Prepare(ID3D12Device* device)
	{
		if (port.device == device)
		{
			if (port.lastRecording != recordingNumber && DeferredDestroy::currentDone)
			{
				port.lastRecording = recordingNumber;
				port.lastUse = DeferredDestroy::currentDone;
			}
			return !port.failed;
		}

		if (port.device)
		{
			if (!port.dxilDots)
				vulkanFailures[port.device] = { port.matrixTest == MatrixTest::Failed, CudaUnavailable() };
			// Descriptor tables, ACO PSOs and tensors can still belong to recorded lists.
			auto done = std::move(port.lastUse);
			DeferredDestroy::Add(std::make_shared<Port>(std::move(port)), std::move(done));
		}
		port = Port{};
		port.device = device;
		port.lastUse = DeferredDestroy::currentDone;
		port.lastRecording = recordingNumber;
		if (auto it = vulkanFailures.find(device); it != vulkanFailures.end())
		{
			if (it->second.matrices)
				port.matrixTest = MatrixTest::Failed;
			port.cudaFailed = it->second.cuda;
		}
		Plugin::acoStatus = 0;
		Plugin::acoUNet = 0;
		Plugin::acoUNetFailed = false;
		generation++;
		for (auto& part : partOff)
			part = false;
		port.increment = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
		// The dot product kernels: SPIR-V on D3D12OnVk, DXIL on the others, of the device's subgroup or wave size
		port.dxilDots = !D3D12OnVk::IsDevice(device);
		port.llpcDots = D3D12OnVk::Llpc(device);
		port.shortIntegers = D3D12OnVk::ShortIntegers(device);
		port.dotTable = (port.dxilDots ? WaveMatrix::DotWaveSize() : D3D12OnVk::DotSubgroupSize(device)) == 64;
		// Only RDNA2, the one it's measured on: waves of 32 may not be the best for other GPUs.
		// It's where the dot products are preferred, which takes Shader Model 6.6 and waves of 32 too
		port.wave32 = port.dxilDots && !port.dotTable && WaveMatrix::Prepare(device).dots.dots == D3D12OnVk::DotProducts::Preferred;
		// Allow comparison with the v20 kernels, without changing any quality settings.
		char oldAco[8]{};
		port.newAco = !(GetEnvironmentVariableA("DLSSG_TO_XEFG_ACO_V20", oldAco, sizeof(oldAco)) == 1 && oldAco[0] == '1');
		// RDNA 3's and 4's objects take the place of the AMD intrinsics' kernels
		const auto layout = WaveMatrix::Layout();
		const auto matrices = layout == WaveMatrix::AmdLayout::Rdna3 ? Aco22::Matrices::Rdna3 :
			layout == WaveMatrix::AmdLayout::Rdna4 ? Aco22::Matrices::Rdna4 : Aco22::Matrices::None;
		if ((port.wave32 || (port.dxilDots && matrices != Aco22::Matrices::None)) && Aco22::Native())
		{
			const auto pci = RealVendor::KernelPciIds(device->GetAdapterLuid());
			port.acoTarget = Aco22::Select(pci);
			if (port.acoTarget.matrices != (port.wave32 ? Aco22::Matrices::None : matrices))
				port.acoTarget = {};
			Log::Info("ACO auto DX12: PCI {:04X}:{:04X}, {}, driver {}", pci >> 16, pci & 0xffff,
				port.acoTarget.machine ? port.acoTarget.name : "no matching object, keeping DXIL", DriverVersion(device));
		}
		Plugin::options.acoDxMatrices = port.acoTarget.matrices != Aco22::Matrices::None;
		Plugin::options.acoDxAvailable = port.acoTarget.machine != 0;
		Plugin::options.acoDxWrong = false;
		Plugin::options.acoDxStatus = 0;
		if (port.dxilDots)
			Log::Info("Compositions: Sharper motion's and Cleaner UI's by the layer in {}", port.wave32 ? "waves of 32" :
				"the waves that the driver chooses");
		if (!(port.magic = CreateBuffer(4096)))
		{
			port.failed = true;
			Log::Error("Network port: creating its buffers failed, XeFG's shaders run");
		}

		return !port.failed;
	}

	// The same for what replaces XeFG's networks
	bool PrepareNetwork(ID3D12Device* device) { return Prepare(device) && !port.networkFailed; }

	// XeFG's descriptor for register reg of type type in the captured dispatch
	D3D12_GPU_DESCRIPTOR_HANDLE Descriptor(const Capture& c, D3D12_DESCRIPTOR_RANGE_TYPE type, UINT reg)
	{
		for (UINT i = 0; i < c.shader->params.size(); i++)
		{
			const auto& p = c.shader->params[i];
			auto arg = c.args.find(i);
			if (p.type != D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE || arg == c.args.end())
				continue;
			for (const auto& r : p.ranges)
				if (r.type == type && r.space == 0 && reg >= r.base && reg - r.base < r.count)
					return { arg->second.value + uint64_t(r.offset + reg - r.base) * port.increment };
		}
		return { 0 };
	}

	constexpr auto Srv = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
	constexpr auto Uav = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;

	// XeFG's root constants (b0, or another register) of the captured dispatch
	const std::vector<uint32_t>* Constants(const Capture& c, UINT reg = 0)
	{
		for (UINT i = 0; i < c.shader->params.size(); i++)
		{
			const auto& p = c.shader->params[i];
			auto arg = c.args.find(i);
			if (p.type == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS && p.reg == reg && p.space == 0 && arg != c.args.end())
				return &arg->second.constants;
		}
		return nullptr;
	}

	// XeFG's root constants of every captured dispatch, at least count words each
	bool AllConstants(const std::vector<Capture>& c, const std::vector<uint32_t>* (&k)[Layers], const uint32_t (&count)[Layers])
	{
		for (uint32_t i = 0; i < Layers; i++)
			if (k[i] = Constants(c[i]); !k[i] || k[i]->size() < count[i])
				return false;
		return true;
	}

	void UavBarrier(ID3D12GraphicsCommandList* list)
	{
		D3D12_RESOURCE_BARRIER b{ D3D12_RESOURCE_BARRIER_TYPE_UAV };
		barrier(list, 1, &b);
	}

	void Use(ID3D12GraphicsCommandList* list, const Kernel& kernel)
	{
		setRootSignature(list, kernel.rootSignature.Get());
		setPipelineState(list, kernel.pso.Get());
	}

	// The cooperative matrices of list's device have the kernels' layout. Until the self-test has answered they don't:
	// it's recorded into list once its kernel is there, and read on a later recording, when the GPU has run it
	bool MatricesTested(ID3D12GraphicsCommandList* list)
	{
		std::scoped_lock guard(lock);
		ComPtr<ID3D12Device> device;
		if (FAILED(list->GetDevice(IID_PPV_ARGS(&device))) || !PrepareNetwork(device.Get()))
			return false;

		constexpr uint32_t Words = 33, Sentinel = 0xD0E5 | 32 << 16, WaitFrames = 240;
		if (port.matrixTest == MatrixTest::NotRun && Ready(device.Get(), { B(PortMatrixSelfTest) }))
		{
			D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_READBACK };
			D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, 4096, 1, 1, 1, DXGI_FORMAT_UNKNOWN, { 1, 0 },
				D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };
			// Only D3D12OnVk takes a shader's writes into mapped memory, and only it has cooperative matrices
			if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON,
				nullptr, IID_PPV_ARGS(&port.matrixTestOut))))
			{
				port.matrixTest = MatrixTest::Failed;
				Log::Error("Network port: creating the matrix self-test's buffer failed, XeFG's shaders run");
				return false;
			}

			Use(list, K(PortMatrixSelfTest));
			setUav(list, 0, port.matrixTestOut->GetGPUVirtualAddress());
			dispatch(list, 1, 1, 1);
			UavBarrier(list);
			port.matrixTest = MatrixTest::Recorded;
		}
		else if (port.matrixTest == MatrixTest::Recorded)
		{
			const uint32_t* words = nullptr;
			if (FAILED(port.matrixTestOut->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint32_t**>(&words)))))
				words = nullptr;

			if (words && words[Words - 1] == Sentinel)
			{
				const auto all = [words](uint32_t code)
					{ return std::all_of(words, words + Words - 1, [code](uint32_t w) { return w >> 16 == code; }); };
				const bool rdna4 = all(0x600D), rdna3 = all(0x600E), ok = rdna4 || rdna3;
				port.matrixTest = ok ? MatrixTest::Passed : MatrixTest::Failed;
				port.matrixLayout = rdna3 ? MatrixLayout::Rdna3 : MatrixLayout::Rdna4;
#ifdef WMMA_EMULATION
				char setting[8]{};
				if (rdna4 && GetEnvironmentVariableA("DLSSG_TO_XEFG_COOP_RDNA3_EMU", setting, sizeof(setting)) &&
					setting[0] == '1')
					port.matrixLayout = MatrixLayout::Rdna3Emulated;
#endif
				if (ok)
					Log::Info("Network port: cooperative matrices have the kernels' {} layout",
						port.matrixLayout == MatrixLayout::Rdna4 ? "RDNA4" :
						port.matrixLayout == MatrixLayout::Rdna3 ? "RDNA3" : "RDNA3 (emulated by shuffles)");
				else
					Log::Warn("Network port: cooperative matrices have another layout ({:08X} {:08X} .. {:08X}), XeFG's "
						"shaders run", words[0], words[1], words[31]);
			}
			else if (!words || ++port.matrixTestFrames > WaitFrames)
			{
				port.matrixTest = MatrixTest::Failed;
				Log::Warn("Network port: the cooperative matrix self-test never answered, XeFG's shaders run");
			}
		}

		return port.matrixTest == MatrixTest::Passed;
	}

	// halo: rows of zeros around the image (the U-Net's pooling convs read 2 past it)
	bool EnsureTensor(Tensor& t, uint32_t width, uint32_t height, uint32_t channels, uint32_t halo = 2)
	{
		if (t.buffer && t.width == width && t.height == height && t.channels == channels && t.rows == height + halo)
			return true;
		if (t.buffer)
			port.retired.push_back(std::move(t.buffer));
		t = { nullptr, width, height, channels, (width + 15) / 16 * 16 + 18, height + halo };
		// The tail takes the reads of pixels past the image and the convs' stores of lanes outside it
		t.buffer = CreateBuffer(uint64_t(channels / 16) * t.rows * t.padded * 16 + 65536);
		return t.buffer != nullptr;
	}

	// One repacking dispatch (PortCoarse.hlsl KIND 10..15): count threads, XeFG's buffers t0 / t1 -> out
	void Repack(ID3D12GraphicsCommandList* list, const Kernel& kernel, ID3D12Resource* out, uint32_t count,
		uint32_t cout, uint32_t chunks, uint32_t group, D3D12_GPU_DESCRIPTOR_HANDLE t0, D3D12_GPU_DESCRIPTOR_HANDLE t1 = {})
	{
		Use(list, kernel);
		const uint32_t constants[4] = { count, cout, chunks, group };
		setConstants(list, 0, 4, constants, 0);
		setTable(list, 1, t0);
		setTable(list, 2, t1.ptr ? t1 : t0);
		setUav(list, 3, out->GetGPUVirtualAddress());
		dispatch(list, (count + 63) / 64, 1, 1);
	}

	// A layer's buffers; the ones it had (another weight layout's) may still be in flight
	bool CreateLayer(Part& part, uint32_t i, uint64_t weightBytes, uint64_t paramBytes)
	{
		if (part.weights[i])
			port.retired.push_back(std::move(part.weights[i]));
		if (part.params[i])
			port.retired.push_back(std::move(part.params[i]));
		part.weights[i] = CreateBuffer(weightBytes);
		part.params[i] = CreateBuffer(paramBytes);
		return part.weights[i] && part.params[i];
	}

	// Whether part's weights are repacked for path's kernels: the LinAlg 16x32x8 ones take other tiles than the rest
	bool Repacked(const Part& part, Path path)
	{
		return part.repacked && part.k32 == K32(path);
	}

	// The repacked buffers are read-only from here on: after each ExecuteCommandLists they decay to common and get
	// promoted on reads
	void ToRead(ID3D12GraphicsCommandList* list, Part& part, bool k32)
	{
		part.k32 = k32;
		// The CUDA kernels' weights are made from these
		part.cudaRepacked = false;
		part.cudaWaited = 0;
		std::vector<D3D12_RESOURCE_BARRIER> barriers;
		for (uint32_t i = 0; i < UNetLayers; i++)
			for (ID3D12Resource* r : { part.weights[i].Get(), part.params[i].Get() })
				if (r)
				{
					D3D12_RESOURCE_BARRIER b{ D3D12_RESOURCE_BARRIER_TYPE_TRANSITION };
					b.Transition = { r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
						D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE };
					barriers.push_back(b);
				}
		barrier(list, UINT(barriers.size()), barriers.data());
		part.repacked = true;
	}

	// An object of a layer's. The log is flushed line by line, so that where the game freezes its last line tells whether the driver
	// was creating the first one (here) or the GPU had got ACO's first work (SendAcoPiece)
	HRESULT MakeNative(Aco22::Direct& direct, const Aco22::Args& args, Aco22::Grid grid, uint32_t layer)
	{
		constexpr double SlowMs = 20.0;
		constexpr uint32_t SlowLines = 20;
		auto& made = port.acoMade;
		const char* const net = grid.image ? "U-Net" : "flow net";
		if (!made.count)
			Log::Info("ACO direct {}: creating its pipelines, first {} layer {}", port.acoTarget.name, net, layer);

		auto table = CreateBuffer(4096, D3D12_HEAP_TYPE_UPLOAD);
		const auto start = std::chrono::steady_clock::now();
		creatingKernel = true;
		const HRESULT hr = direct.Init(port.device, port.acoTarget, args, table, grid);
		creatingKernel = false;
		const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
		made.count++;
		made.ms += ms;
		made.most = (std::max)(made.most, ms);
		if (ms > SlowMs && made.slow++ < SlowLines)
			Log::Info("ACO direct {}: the driver took {:.1f} ms for the pipeline of {} layer {}", port.acoTarget.name, ms, net, layer);
		return hr;
	}

	// Called with the recording lock. A different tensor address, extent or scale
	// needs another immutable table. Leave the old one alive for queued frames.
	// Making an object takes the driver a moment: Later once acoBudget of them are made in this recording
	enum class NativeState { Ready, Later, Failed };
	NativeState PrepareDirect(std::shared_ptr<Aco22::Direct>& entry, uint32_t layer, const UINT (&words)[12], Aco22::Grid grid,
		const Aco22::Buffers& buffers)
	{
		const UINT groups = grid.spatial;
		if (entry && entry->grid.image == grid.image && entry->grid.kind == grid.kind && entry->Matches(words, groups, buffers))
			return NativeState::Ready;

		Aco22::Args args{};
		args.format = port.acoTarget.Format();
		if (grid.image)
			Aco22::UNetWords(args, words, groups); // Set has the first twelve again
		args.words[12] = groups;
		if (!groups || groups > 65535 || !args.Set(words, buffers[0], buffers[1], buffers[2], buffers[3]) ||
			((args.words[25] | args.words[29]) & 0x4000u))
			return NativeState::Failed;
		if (!port.acoBudget)
			return NativeState::Later;
		port.acoBudget--;

		auto next = std::make_shared<Aco22::Direct>();
		const HRESULT hr = MakeNative(*next, args, grid, layer);
		if (FAILED(hr))
		{
			Log::Warn("ACO direct {}: kernel {} layer {} failed {:08X}", port.acoTarget.name, unsigned(grid.kind), layer, unsigned(hr));
			return NativeState::Failed;
		}
		next->Retain(buffers);
		if (entry)
			DeferredDestroy::Add(std::move(entry));
		entry = std::move(next);
		return NativeState::Ready;
	}

	bool AcoRejected(Aco22::Flow kind) { return port.acoRejected & 1u << unsigned(kind); }

	// Whether ACO's kernels are the matrix ones, for path
	bool AcoMatrices(Path path) { return path == Path::AmdIntrinsics && port.acoTarget.matrices != Aco22::Matrices::None; }

	// The constants of a flow net's layer i, for PrepareDirect
	std::array<UINT, 12> FlowWords(const Part& part, const std::vector<uint32_t>* const k[Layers], const std::vector<Capture>& c, uint32_t i)
	{
		const auto& t = part.tensors;
		return { t[i].width, t[i].height, t[i].padded, (*k[i])[9], (*k[i])[10], 0, t[i - 1].height, t[i - 1].padded, c[i].shader->clamp,
			0x58544632, 0xBA75C819, 0x079EFACE };
	}

	// Prepare all six immutable tables before recording any of this net's direct
	// dispatches. An unsupported kernel cannot disable the other net or size classes.
	// later: not all of them are made yet, nothing of the set may be used in this recording
	bool PrepareFlow(Aco22::Flow kind, Part& part, const std::vector<uint32_t>* const k[Layers], const std::vector<Capture>& c, bool& later)
	{
		if (AcoRejected(kind))
			return false;
		const auto& t = part.tensors;
		const uint32_t base = &part == &port.coarse ? 6 : kind == Aco22::Flow::Legacy ? 12 : 0;
		const auto grid = Aco22::DispatchGrid(kind, t[1].width, t[1].height);
		if (!grid.spatial || t[1].channels != (base == 6 ? 224u : 64u))
			return false;
		for (uint32_t i = 2; i < 8; ++i)
		{
			UINT words[12];
			std::ranges::copy(FlowWords(part, k, c, i), words);
			const Aco22::Buffers buffers{ t[i - 1].buffer.Get(), part.weights[i].Get(), part.params[i].Get(), t[i].buffer.Get(), nullptr };
			const auto state = PrepareDirect(port.aco[base + i - 2], i, words, grid, buffers);
			if (state == NativeState::Later)
			{
				later = true;
				return false;
			}
			if (state == NativeState::Failed)
			{
				port.acoRejected |= 1u << unsigned(kind);
				// Nothing from the failed set may be used. Retire any previous
				// tables with queued commands, including a partially replaced set.
				for (uint32_t j = base; j < base + 6; ++j)
					if (port.aco[j])
						DeferredDestroy::Add(std::move(port.aco[j]));
				return false;
			}
		}
		return true;
	}

	void RetireNativeUNet(bool side);

	void ReleaseAcoChecks()
	{
		auto& checks = port.acoChecks;
		for (ComPtr<ID3D12Resource>* buffer : { std::addressof(checks.target), std::addressof(checks.fill), std::addressof(checks.readback) })
			if (*buffer)
				port.retired.push_back(std::move(*buffer));
		if (checks.direct)
			DeferredDestroy::Add(std::move(checks.direct));
		checks.targetBytes = 0;
		checks.idle = 0; // the next ones have their time too
		checks.flight = {};
	}

	constexpr const char* AcoNetNames[AcoNets]{ "coarse", "refinement", "U-Net", "side U-Net" };

	void LogAcoPassed(uint32_t net)
	{
		if (const auto& check = port.acoChecks.nets[net]; check.Passed() && check.Compared())
			Log::Info("ACO check: {}: its kernels write what the regular ones do, they may run. {} pipelines created so far, {:.1f} ms in all, "
				"{:.1f} ms the slowest", AcoNetNames[net], port.acoMade.count, port.acoMade.ms, port.acoMade.most);
	}

	// What the GPU has written for the piece in flight, compared. At the start of a recording, before anything of ACO's is chosen for
	// it: one wrong piece, and one more to be sure, and no kernel of ACO's runs on this device
	void CollectAcoCheck()
	{
		// Idle: well over the time between two pieces of a network that isn't recorded in every evaluation, or the buffers would be
		// made again for each piece
		constexpr uint32_t MostRecordings = 600, IdleRecordings = 8 * Aco22::Check::Rarely;
		auto& checks = port.acoChecks;
		checks.sinceWatched++;
		auto& flight = checks.flight;
		if (!flight.on)
		{
			if (checks.readback && ++checks.idle > IdleRecordings)
				ReleaseAcoChecks();
			return;
		}
		constexpr uint64_t Piece = Aco22::Check::Piece;
		const uint8_t* data = nullptr;
		// The ticket alone doesn't say that the pieces are there: the GPU may copy it before them. AcoCheckFree has seen to it that
		// done goes by the GPU
		const bool due = ++flight.recordings > 2 && flight.done && flight.done();
		// The list may never have run: its buffers go, and the piece is recorded again
		if (due && FAILED(checks.readback->Map(0, nullptr, reinterpret_cast<void**>(const_cast<uint8_t**>(&data)))))
			data = nullptr;
		uint32_t ticket = 0;
		if (data)
			std::memcpy(&ticket, data + 2 * Piece, sizeof(ticket));
		constexpr D3D12_RANGE nothing{};
		if (ticket != flight.ticket)
		{
			if (data)
				checks.readback->Unmap(0, &nothing);
			if (flight.recordings > MostRecordings)
				ReleaseAcoChecks();
			return;
		}

		flight.on = false;
		auto& check = checks.nets[flight.net];
		if (check.Generation() != flight.generation) // another size by now
		{
			checks.readback->Unmap(0, &nothing);
			return;
		}
		const auto found = Aco22::Check::Compare(data, data + Piece, flight.shape, flight.window);
		checks.readback->Unmap(0, &nothing);

		const auto& s = flight.shape;
		const bool exact = flight.net < AcoUNetNet;
		const auto answer = flight.watch ? check.ReadWatched(found, exact) : check.Read(found, s, flight.window, exact);
		if (answer == Aco22::Check::Answer::Fine)
		{
			if (!flight.watch)
				LogAcoPassed(flight.net);
			return;
		}
		const auto what = std::format("{} layer {} ({}), {}x{}{}: {} of {} bytes differ, {} of {} pixels weren't written; the first at {},{} "
			"channel {}: {} instead of {}", AcoNetNames[flight.net], flight.layer, flight.kernel, s.width, s.height,
			flight.watch ? std::format(", in use, after {} right pieces", check.Watched()) : std::string(), found.wrong + found.close,
			found.bytes, found.missing, found.pixels, found.x, found.y, found.channel, found.aco, found.regular);
		if (answer == Aco22::Check::Answer::Repeat)
		{
			Log::Info("ACO check: {}. Once more to be sure", what);
			return;
		}
		Log::Warn("ACO check: {}. ACO stays off, the regular kernels run: {} with driver {} doesn't run its machine code as it should. "
			"Another driver version may", what, port.acoTarget.name, DriverVersion(port.device));
		port.acoWrong = true;
		Plugin::ReportAcoFault(std::format("{} layer {} ({}), {}x{}{}\n{} of {} bytes differ, {} of {} pixels not written\n"
			"First at {},{} channel {}: {} instead of {}\nDriver {}", AcoNetNames[flight.net], flight.layer, flight.kernel, s.width, s.height,
			flight.watch ? ", in use" : "", found.wrong + found.close, found.bytes, found.missing, found.pixels, found.x, found.y,
			found.channel, found.aco, found.regular, DriverVersion(port.device)));
		Plugin::options.acoDxWrong = true;
		Plugin::options.acoDxStatus = 0;
		Plugin::acoUNet = 0;
		port.acoCoarse = false;
		for (auto& entry : port.aco)
			if (entry)
				DeferredDestroy::Add(std::move(entry));
		RetireNativeUNet(false);
		RetireNativeUNet(true);
		ReleaseAcoChecks();
	}

	// Whether a piece can be compared in this recording: one at a time, and the times that are being taken are of the network alone
	bool AcoCheckFree()
	{
		auto& checks = port.acoChecks;
		// Without the GPU's progress a piece could be read before it's all there, and pass or fail for what an earlier one left. No
		// piece is compared then, so ACO isn't taken. The first evaluation never knows
		if (!DeferredDestroy::currentKnown)
		{
			if (++checks.unknown == 120)
				Log::Info("ACO check: the GPU's progress can't be read here, so nothing can be compared: the regular kernels run");
			return false;
		}
		checks.unknown = 0;
		return !checks.flight.on && !Plugin::options.profile && !Timing::MeasureState().running;
	}

	// And with its buffers. Only once a piece is due: until one is sent, CollectAcoCheck counts them as idle
	bool AcoCheckReady()
	{
		constexpr uint64_t Piece = Aco22::Check::Piece;
		auto& checks = port.acoChecks;
		return AcoCheckFree() && (checks.fill || (checks.fill = CreateBuffer(Piece + 256, D3D12_HEAP_TYPE_UPLOAD))) &&
			(checks.readback || (checks.readback = CreateBuffer(2 * Piece + 256, D3D12_HEAP_TYPE_READBACK)));
	}

	// Whether a piece of what a network on ACO shows is compared in this recording. Those of the networks come one by one with a pause,
	// not in frames next to each other. The second look at a wrong one doesn't wait
	bool AcoWatchDue(Aco22::Check& check)
	{
		constexpr uint32_t Apart = 16;
		return check.Watch(AcoCheckFree() && (check.Suspect() || port.acoChecks.sinceWatched >= Apart)) && AcoCheckReady();
	}

	// The buffer that takes a layer's second output, for tensors of up to bytes
	ID3D12Resource* AcoCheckTarget(uint64_t bytes)
	{
		auto& checks = port.acoChecks;
		if (!checks.target || checks.targetBytes < bytes)
		{
			if (checks.target)
				port.retired.push_back(std::move(checks.target));
			checks.targetBytes = 0;
			if (!(checks.target = CreateBuffer(bytes)))
				return nullptr;
			checks.targetBytes = bytes;
		}
		return checks.target.Get();
	}

	uint64_t TensorBytes(const Tensor& t) { return t.buffer ? t.buffer->GetDesc().Width : 0; }

	Aco22::Shape ShapeOf(const Tensor& t) { return { t.width, t.height, t.channels, t.padded, t.rows }; }

	void Turn(ID3D12GraphicsCommandList* list, ID3D12Resource* buffer, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
	{
		D3D12_RESOURCE_BARRIER b{ D3D12_RESOURCE_BARRIER_TYPE_TRANSITION };
		b.Transition = { buffer, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, before, after };
		barrier(list, 1, &b);
	}

	// One of ACO's kernels, and what makes the next one wait for it. It reaches its buffers through a table that the driver knows nothing
	// of. So that no driver takes it for one that writes nothing, whose UAV barrier could be left out, what it wrote also changes state.
	// Also where nothing else has used the buffer in these lists, so that it's in COMMON: for a buffer in COMMON a barrier may name
	// any state that it can be promoted to as the one before (Microsoft's "Using Resource Barriers", Performance implications)
	void RunNative(ID3D12GraphicsCommandList* list, const Aco22::Direct& native, ID3D12Resource* out)
	{
		setRootSignature(list, native.pipeline.root.Get());
		setPipelineState(list, native.pipeline.pso.Get());
		setConstants(list, 0, 48, native.args.words, 0);
		Profile::suffix = " ACO";
		dispatch(list, native.grid.x, native.grid.y, 1);
		Profile::suffix = "";
		UavBarrier(list);
		Turn(list, out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
		Turn(list, out, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	}

	// Check::Fill's piece and the next ticket, for the GPU to copy. False: not in this recording. watch: only the ticket is needed
	bool FillAcoPiece(const Aco22::Shape& shape, const Aco22::Window& window, bool watch = false)
	{
		constexpr uint64_t Piece = Aco22::Check::Piece;
		constexpr D3D12_RANGE nothing{};
		auto& checks = port.acoChecks;
		uint8_t* data = nullptr;
		if (!window.lines || window.bytes > Piece || FAILED(checks.fill->Map(0, &nothing, reinterpret_cast<void**>(&data))))
			return false;
		if (!watch)
			Aco22::Check::Fill(data, shape, window);
		const uint32_t ticket = ++checks.ticket;
		std::memcpy(data + Piece, &ticket, sizeof(ticket));
		checks.fill->Unmap(0, nullptr);
		return true;
	}

	// A piece of a buffer that is written as a UAV, to where the CPU reads the regular kernel's or ACO's
	void CopyAcoPiece(ID3D12GraphicsCommandList* list, ID3D12Resource* from, const Aco22::Window& window, bool aco)
	{
		Turn(list, from, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
		list->CopyBufferRegion(port.acoChecks.readback.Get(), aco ? Aco22::Check::Piece : 0, from, window.offset, window.bytes);
		Turn(list, from, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	}

	// Both pieces are recorded: the ticket after them
	void SendAcoPiece(ID3D12GraphicsCommandList* list, AcoNet net, uint32_t layer, const char* kernel, const Aco22::Shape& shape,
		const Aco22::Window& window, bool watch)
	{
		constexpr uint64_t Piece = Aco22::Check::Piece;
		auto& checks = port.acoChecks;
		list->CopyBufferRegion(checks.readback.Get(), 2 * Piece, checks.fill.Get(), Piece, sizeof(uint32_t));
		checks.flight = { true, watch, uint32_t(net), checks.nets[net].Generation(), layer, checks.ticket, 0, kernel, shape, window,
			DeferredDestroy::currentDone };
		checks.idle = 0;
		if (watch)
			checks.sinceWatched = 0;
		if (auto& nets = port.acoMade.nets; !(nets & 1u << net))
		{
			nets |= 1u << net;
			Log::Info("ACO check: {}: the first piece is recorded, layer {}, the GPU runs it next", AcoNetNames[net], layer);
		}
	}

	// The machine code once more on what a regular kernel has just made tensor from, into the target, and a piece of both to where the
	// CPU reads it. tensor is left as it was, and nothing that follows reads the other one
	void RecordAcoCheck(ID3D12GraphicsCommandList* list, AcoNet net, uint32_t layer, const char* kernel, const Tensor& tensor)
	{
		auto& checks = port.acoChecks;
		const auto shape = ShapeOf(tensor);
		const auto window = checks.nets[net].Next(shape);
		if (!FillAcoPiece(shape, window))
			return;
		auto* const target = checks.target.Get();
		list->CopyBufferRegion(target, window.offset, checks.fill.Get(), 0, window.bytes);
		Turn(list, target, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		RunNative(list, *checks.direct, target);
		CopyAcoPiece(list, target, window, true);
		CopyAcoPiece(list, tensor.buffer.Get(), window, false);
		SendAcoPiece(list, net, layer, kernel, shape, window, false);
	}

	// ---- RDNA 3 and 4: Overclockers' kernels (aco/Overclockers.h). A network takes them all or none, but for the layers that its
	// lossy options leave on the port's own ----

	Overclockers::Memory MemoryOf(ID3D12Resource* buffer)
	{
		return buffer ? Overclockers::Memory{ buffer->GetGPUVirtualAddress(), buffer->GetDesc().Width } : Overclockers::Memory{};
	}

	Overclockers::Tensor TensorOf(const Tensor& t)
	{
		return { MemoryOf(t.buffer.Get()), t.width, t.height, t.channels, t.padded, t.rows };
	}

	// TunedNative.inl
	bool DeferTail(Recording& r, uint32_t W, uint32_t H, const Overclockers::Tensor& in, const Overclockers::Memory& weights,
		const Overclockers::Memory& params, const Overclockers::Pass& layer, const Overclockers::Tables& tables);

	// The pipelines of all the passes. Making one takes the driver a moment, as PrepareDirect's
	NativeState PreparePasses(std::span<const Overclockers::Pass> passes)
	{
		constexpr double SlowMs = 20.0;
		constexpr uint32_t SlowLines = 20;
		if (!port.acoPipelines)
			port.acoPipelines = std::make_shared<Overclockers::Pipelines>();
		auto& made = port.acoMade;
		for (const auto& pass : passes)
		{
			if (!pass.Valid())
			{
				Log::Warn("ACO {}: kernel {} can't take its {} x {} x {} groups", port.acoTarget.name, unsigned(pass.kernel), pass.x, pass.y, pass.z);
				return NativeState::Failed;
			}
			if (port.acoPipelines->pso[size_t(pass.kernel)])
				continue;
			if (!port.acoBudget)
				return NativeState::Later;
			port.acoBudget--;
			if (!made.count)
				Log::Info("ACO {}: creating its pipelines (Overclockers' XeFG-Native-ACO kernels), first {}", port.acoTarget.name, unsigned(pass.kernel));
			const auto start = std::chrono::steady_clock::now();
			creatingKernel = true;
			const HRESULT hr = port.acoPipelines->Create(port.device, port.acoTarget, pass.kernel);
			creatingKernel = false;
			const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
			made.count++;
			made.ms += ms;
			made.most = (std::max)(made.most, ms);
			if (ms > SlowMs && made.slow++ < SlowLines)
				Log::Info("ACO {}: the driver took {:.1f} ms for the pipeline of kernel {}", port.acoTarget.name, ms, unsigned(pass.kernel));
			if (FAILED(hr))
			{
				Log::Warn("ACO {}: kernel {} failed {:08X}", port.acoTarget.name, unsigned(pass.kernel), unsigned(hr));
				return NativeState::Failed;
			}
		}
		return NativeState::Ready;
	}

	// Its pipeline is there. As theirs, one UAV barrier after it
	void RunPass(ID3D12GraphicsCommandList* list, const Overclockers::Pass& pass, const Overclockers::Tables& tables = {})
	{
		setRootSignature(list, port.acoPipelines->root.Get());
		setPipelineState(list, port.acoPipelines->pso[size_t(pass.kernel)].Get());
		setConstants(list, 0, pass.used, pass.words, 0);
		for (UINT i = 0; i < 4; i++)
			if (tables.at[i].ptr)
				setTable(list, i + 1, tables.at[i]);
		Profile::suffix = " ACO";
		dispatch(list, pass.x, pass.y, pass.z);
		Profile::suffix = "";
		UavBarrier(list);
	}

	// RecordAcoCheck for one of these: pass, which would write tensor, writes the check's target instead. most: the bytes of the largest
	// of the network's tensors
	void CheckPass(ID3D12GraphicsCommandList* list, AcoNet net, uint32_t layer, const Tensor& tensor, uint64_t most, Overclockers::Pass pass,
		const Overclockers::Tables& tables = {})
	{
		auto& checks = port.acoChecks;
		if (!checks.nets[net].Due(net < AcoUNetNet ? checks.nets[net].Step() : layer) || !AcoCheckReady() || PreparePasses({ &pass, 1 }) != NativeState::Ready)
			return;
		auto* const target = AcoCheckTarget(most);
		const auto shape = ShapeOf(tensor);
		const auto window = checks.nets[net].Next(shape);
		if (!target || !FillAcoPiece(shape, window))
			return;
		pass.Buffer(2, port.acoTarget, MemoryOf(target)); // every kernel's output is there
		list->CopyBufferRegion(target, window.offset, checks.fill.Get(), 0, window.bytes);
		Turn(list, target, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		RunPass(list, pass, tables);
		CopyAcoPiece(list, target, window, true);
		CopyAcoPiece(list, tensor.buffer.Get(), window, false);
		SendAcoPiece(list, net, layer, "ACO", shape, window, false);
	}

	// The passes of a flow net's convs, 1 to 7
	Overclockers::Pass FlowPass(const Part& part, const std::vector<uint32_t>* const k[Layers], const std::vector<Capture>& c, uint32_t i)
	{
		return Overclockers::FlowConv(port.acoTarget, i, TensorOf(part.tensors[i - 1]), TensorOf(part.tensors[i]), MemoryOf(part.weights[i].Get()),
			MemoryOf(part.params[i].Get()), (*k[i])[9], (*k[i])[10], c[i].shader->clamp);
	}

	const char* FlowName(Aco22::Flow kind)
	{
		return kind == Aco22::Flow::Legacy ? "ACO256" : kind == Aco22::Flow::Refine ? "ACO64" : "ACO";
	}

	// One of the port's 3x3 convs (PortConv.hlsl, PortConvDot.comp / .hlsl) from tensor src to dst, UAV barrier after it
	void RecordConv(ID3D12GraphicsCommandList* list, Path path, const Kernel& kernel, const ConvConfig& cfg,
		const Tensor& src, const Tensor& dst, ID3D12Resource* weights, ID3D12Resource* params, uint32_t posScale,
		uint32_t shifts, uint32_t clamp, const Aco22::Direct* native = nullptr)
	{
		if (native)
			return RunNative(list, *native, dst.buffer.Get());
		Use(list, kernel);
		const bool dot = path == Path::DotProduct;
		const uint32_t unitsX = dot ? 0 : ((dst.width + 15) / 16 + cfg.MT - 1) / cfg.MT;
		const uint32_t k[12] = { dst.width, dst.height, dst.padded, posScale, shifts, unitsX, src.height, src.padded,
			clamp, 0, 0, 0 };
		setConstants(list, 0, 12, k, 0);
		setUav(list, 1, src.buffer->GetGPUVirtualAddress());
		setSrv(list, 2, weights->GetGPUVirtualAddress());
		setSrv(list, 3, params->GetGPUVirtualAddress());
		setUav(list, 4, dst.buffer->GetGPUVirtualAddress());
		if (path == Path::AmdIntrinsics)
			setUav(list, 5, port.magic->GetGPUVirtualAddress());
		if (dot)
		{
			// Pixels of the row-major image and OC output channels per group
			const uint32_t pixels = cfg.LANES * cfg.WAVES / cfg.KSPLIT * cfg.PX;
			const uint32_t groups = (dst.width * dst.height + pixels - 1) / pixels;
			const uint32_t channels = dst.channels / cfg.OC;
			dispatch(list, cfg.channelsFirst ? channels : groups, cfg.channelsFirst ? groups : channels, 1);
		}
		else
		{
			const uint32_t perGroup = cfg.WAVES / cfg.KSPLIT;
			dispatch(list, (unitsX * dst.height + perGroup - 1) / perGroup, dst.channels / 16 / cfg.NT, 1);
		}
		UavBarrier(list);
	}

	// After a flow net that ran on the regular kernels, which hasn't passed yet. All its layers run once more on ACO, with the objects, the
	// tensors and the barriers that they'd be shown with, and a piece of layer i is compared. Nothing reads what they write: the
	// first tensor isn't written, and the last one, which a later evaluation may take again, gets back what it had
	void RehearseFlow(ID3D12GraphicsCommandList* list, AcoNet net, uint32_t i, uint32_t base, Aco22::Flow kind, Part& part,
		const std::vector<uint32_t>* const k[Layers], const std::vector<Capture>& c)
	{
		constexpr auto Write = D3D12_RESOURCE_STATE_UNORDERED_ACCESS, From = D3D12_RESOURCE_STATE_COPY_SOURCE,
			To = D3D12_RESOURCE_STATE_COPY_DEST;
		auto& checks = port.acoChecks;
		auto& check = checks.nets[net];
		const auto& t = part.tensors;
		auto *const last = t[7].buffer.Get(), *const buffer = t[i].buffer.Get();
		const uint64_t bytes = TensorBytes(t[7]);
		bool later = false;
		if (!check.Due(check.Step()) || !AcoCheckReady() || !PrepareFlow(kind, part, k, c, later))
			return;
		auto* const saved = AcoCheckTarget(bytes);
		const auto shape = ShapeOf(t[i]);
		const auto window = check.Next(shape);
		if (!saved || !FillAcoPiece(shape, window))
			return;

		CopyAcoPiece(list, buffer, window, false);
		Turn(list, last, Write, From);
		list->CopyBufferRegion(saved, 0, last, 0, bytes);
		Turn(list, last, From, Write);
		Turn(list, buffer, Write, To);
		list->CopyBufferRegion(buffer, window.offset, checks.fill.Get(), 0, window.bytes);
		Turn(list, buffer, To, Write);
		for (uint32_t l = 2; l < 8; l++)
			RunNative(list, *port.aco[base + l - 2], t[l].buffer.Get());
		CopyAcoPiece(list, buffer, window, true);
		Turn(list, saved, To, From);
		Turn(list, last, Write, To);
		list->CopyBufferRegion(last, 0, saved, 0, bytes);
		Turn(list, last, To, Write);
		SendAcoPiece(list, net, i, FlowName(kind), shape, window, false);
	}

	// After a flow net that ran on ACO: now and then the regular kernel makes one of its layers again from the same input, into the
	// target, and a piece of it is compared with the one that was shown
	void WatchFlow(ID3D12GraphicsCommandList* list, AcoNet net, Aco22::Flow kind, const Part& part, Path path, const Kernel& kernel,
		const ConvConfig& cfg, const std::vector<uint32_t>* const k[Layers], const std::vector<Capture>& c, uint32_t convs = 6)
	{
		auto& check = port.acoChecks.nets[net];
		if (!AcoWatchDue(check))
			return;
		const uint32_t i = 2 + check.WatchLayer(convs);
		const auto& t = part.tensors;
		Tensor again = t[i];
		again.buffer = AcoCheckTarget(TensorBytes(t[i]));
		const auto shape = ShapeOf(t[i]);
		const auto window = check.WatchPiece(shape);
		if (!again.buffer || !FillAcoPiece(shape, window, true))
			return;
		RecordConv(list, path, kernel, cfg, t[i - 1], again, part.weights[i].Get(), part.params[i].Get(), (*k[i])[9], (*k[i])[10],
			c[i].shader->clamp);
		CopyAcoPiece(list, again.buffer.Get(), window, false);
		CopyAcoPiece(list, t[i].buffer.Get(), window, true);
		SendAcoPiece(list, net, i, FlowName(kind), shape, window, true);
	}

	// What recording a part gave. Failed: nothing recorded that matters, XeFG's dispatches run and the part is off.
	// NotReady: the same for this frame only (kernels are still being created)
	enum class Result { Failed, NotReady, Done };

	// ---- The convs on CUDA kernels (Path::Cuda, NvCuda.h): shaders/PortCuda.cu's, with tensors and weights in layouts
	// of their own (shaders/PortCudaLayout.h). A part's other kernels stay the DXIL ones the dot product path has, so
	// a flow net's first tensor is converted for its convs and their outputs the head reads converted back, and the
	// U-Net's ends copy XeFG's textures (shaders/PortCudaCopy.hlsl) ----

	// Where a CUDA kernel reaches a buffer, for its arguments. A D3D12OnVk device's root descriptors take another
	// address, GetGPUVirtualAddress's
	uint64_t Address(const ComPtr<ID3D12Resource>& buffer) { return NvCuda::Address(buffer.Get()); }
	uint64_t Address(const Tensor& t) { return Address(t.buffer); }

	const CudaPick& Pick(CudaLayer layer, int sizeClass)
	{
		// By what the kernels the driver picked are built for: Ada's (sm_89) take Ampere's picks
		const CudaFamily family = port.cudaSm < 80 ? CudaFamily::Turing : port.cudaSm < 100 ? CudaFamily::Ampere
			: CudaFamily::Blackwell;
		for (const auto& pick : CudaPicks)
			if (pick.family == family && pick.layer == layer && pick.sizeClass == sizeClass)
				return pick;
		return CudaPicks[0];
	}

	// A tensor of the CUDA kernels: rows x padded pixels of channels bytes, the image at (1, 1), zeros around it
	bool EnsurePm(Tensor& t, uint32_t width, uint32_t height, uint32_t channels)
	{
		if (t.buffer && t.width == width && t.height == height && t.channels == channels)
			return true;
		if (t.buffer)
			port.retired.push_back(std::move(t.buffer));
		t = { nullptr, width, height, channels, (width + 15) / 16 * 16 + 18, height + 4 };
		t.buffer = CreateBuffer(PortCuda::TensorBytes(t.padded, t.rows, channels));
		return t.buffer != nullptr;
	}

	// A launch of a created kernel, UAV barrier after it. NVAPI gets the list without the port looking on: what it
	// calls on it isn't XeFG's. D3D12OnVk records its launch with barriers of its own around it
	bool Launch(ID3D12GraphicsCommandList* list, const CudaSpec& spec, const PortCuda::Launch& launch)
	{
		auto& arguments = port.cudaArguments.emplace_back();
		std::copy_n(launch.args, launch.count, arguments.begin());
		if (port.cudaArguments.size() > 4096)
			port.cudaArguments.pop_front();

		Recording* const suspended = std::exchange(recording, nullptr);
		const bool ok = NvCuda::Launch(list, K(Key(spec)).cuda, launch.gridX, launch.gridY, { arguments.data(), launch.count });
		recording = suspended;
		UavBarrier(list);
		if (!ok && !port.cudaFailed)
		{
			port.cudaFailed = true;
			Log::Error("Network port: the driver refused the launch of the CUDA kernel {}, the CUDA kernels stay off",
				spec.name);
		}
		return ok;
	}

	// The CUDA kernels run on list's device and give the right answer (shaders/PortCuda.cu selftest: buffers reached
	// by their addresses, the matrix multiply's registers where the kernels expect them). Until that is known they
	// don't: the test is recorded into list once its kernels are there, its answer copied and read on later
	// recordings, when the GPU has run it
	bool CudaTested(ID3D12GraphicsCommandList* list)
	{
		std::scoped_lock guard(lock);
		ComPtr<ID3D12Device> device;
		if (FAILED(list->GetDevice(IID_PPV_ARGS(&device))) || !Prepare(device.Get()) || port.cudaFailed)
			return false;

		// Recordings between the steps: several go into one command list, which the GPU runs after the last of them
		constexpr uint32_t Between = 8, WaitFrames = 240;
		if (port.cudaTest == CudaTest::NotRun && Ready(device.Get(), { C(CudaTestFill), C(CudaTestRun) }))
		{
			D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_READBACK };
			D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, 4096, 1, 1, 1, DXGI_FORMAT_UNKNOWN, { 1, 0 },
				D3D12_TEXTURE_LAYOUT_ROW_MAJOR };
			port.cudaTestData = CreateBuffer(4096);
			port.cudaTestOut = CreateBuffer(4096);
			if (!port.cudaTestData || !port.cudaTestOut || FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE,
				&desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&port.cudaTestReadback))))
			{
				port.cudaTest = CudaTest::Failed;
				Log::Error("Network port: creating the CUDA self-test's buffers failed, XeFG's shaders run");
				return false;
			}

			PortCuda::Launch fill{ 1, 1, 1 }, test{ 1, 1, 2 };
			fill.args[0] = test.args[0] = Address(port.cudaTestData);
			test.args[1] = Address(port.cudaTestOut);
			if (!test.args[0] || !test.args[1])
			{
				port.cudaTest = CudaTest::Failed;
				Log::Error("Network port: the device gives no addresses of buffers for CUDA kernels, XeFG's shaders run");
				return false;
			}

			const bool recorded = Launch(list, CudaTestFill, fill) && Launch(list, CudaTestRun, test);
			port.cudaTest = recorded ? CudaTest::Recorded : CudaTest::Failed;
			port.cudaTestFrames = 0;
		}
		else if (port.cudaTest == CudaTest::Recorded && ++port.cudaTestFrames >= Between)
		{
			list->CopyBufferRegion(port.cudaTestReadback.Get(), 0, port.cudaTestOut.Get(), 0, PortCuda::SelfTestWords * 4);
			port.cudaTest = CudaTest::Copied;
			port.cudaTestFrames = 0;
		}
		else if (port.cudaTest == CudaTest::Copied && ++port.cudaTestFrames >= Between)
		{
			const uint32_t* words = nullptr;
			const D3D12_RANGE range{ 0, PortCuda::SelfTestWords * 4 };
			if (FAILED(port.cudaTestReadback->Map(0, &range, reinterpret_cast<void**>(const_cast<uint32_t**>(&words)))))
				words = nullptr;

			if (words && words[128] >> 16 == 0xC0DA)
			{
				uint32_t sm = 0;
				const bool ok = PortCuda::SelfTestPasses(words, sm);
				port.cudaTest = ok ? CudaTest::Passed : CudaTest::Failed;
				port.cudaSm = sm;
				if (ok)
					Log::Info("Network port: the CUDA kernels (built for sm_{}) give the right answer", sm);
				else
					Log::Warn("Network port: the CUDA kernels (sm_{}) give another answer than expected ({:08X} {:08X} .. "
						"{:08X}), XeFG's shaders run", sm, words[0], words[1], words[127]);
			}
			else if (!words || port.cudaTestFrames > WaitFrames)
			{
				port.cudaTest = CudaTest::Failed;
				Log::Warn("Network port: the CUDA self-test never answered, XeFG's shaders run");
			}

			if (words)
			{
				const D3D12_RANGE none{};
				port.cudaTestReadback->Unmap(0, &none);
			}
		}

		return port.cudaTest == CudaTest::Passed;
	}

	// Something of the CUDA path failed on this device, where it stays off. NotReady: the part at hand runs XeFG's own
	// shaders, whatever of it was recorded so far only wrote the port's own buffers
	Result CudaOff(const char* what)
	{
		if (!port.cudaFailed)
		{
			port.cudaFailed = true;
			Log::Error("Network port: {} failed, the CUDA kernels stay off", what);
		}
		return Result::NotReady;
	}

	// Whether the port's own repack of part, which the CUDA kernels' repack reads the output of, ran long enough ago
	// for the GPU to have surely run it: the two are recorded several recordings apart, so that weights made once
	// don't hang on how a Dispatch and a launch are ordered within one command list
	bool CudaRepackDue(Part& part)
	{
		constexpr uint32_t Recordings = 8;
		return part.cudaRepacked || part.cudaWaited++ >= Recordings;
	}

	// A conv's weights and params for the CUDA kernels, from the port's own (RepackCoarse, RepackRefine, RepackUNet).
	// ordered: its input tensor is one a CUDA kernel wrote; split: the params are the U-Net's
	struct CudaLayerShape
	{
		uint32_t i, cin, cout;
		bool ordered, split;
	};

	bool RepackCuda(ID3D12GraphicsCommandList* list, Part& part, std::span<const CudaLayerShape> layers)
	{
		UavBarrier(list);
		for (const auto& l : layers)
		{
			// The ones it had may still be in flight
			if (part.cudaWeights[l.i])
				port.retired.push_back(std::move(part.cudaWeights[l.i]));
			if (part.cudaParams[l.i])
				port.retired.push_back(std::move(part.cudaParams[l.i]));
			part.cudaWeights[l.i] = CreateBuffer(PortCuda::WeightBytes(l.cin, l.cout, port.cudaSm));
			part.cudaParams[l.i] = CreateBuffer(l.cout * 8);
			if (!part.cudaWeights[l.i] || !part.cudaParams[l.i])
				return false;
			if (!Launch(list, CudaRepackW, PortCuda::RepackWeights(l.cin, l.cout, l.ordered, port.cudaSm,
					Address(part.weights[l.i]), Address(part.cudaWeights[l.i]), CudaRepackW.warps)) ||
				!Launch(list, CudaRepackP, PortCuda::RepackParams(l.cout, l.split, Address(part.params[l.i]),
					Address(part.cudaParams[l.i]), CudaRepackP.warps)))
				return false;
		}
		part.cudaRepacked = true;
		return true;
	}

	// A flow net's seven convs (its layers 1 to 7, the first of them strided, cin -> cout channels, then cout -> cout)
	// on CUDA kernels: tensors[0] -> pm[0] -> the convs through pm[1 .. 7] -> tensors[1] and tensors[7], which the
	// head reads. k, c: XeFG's constants and captured dispatches of the layers
	bool EnsureFlowPm(Part& part, uint32_t cin, uint32_t cout)
	{
		const auto& t = part.tensors;
		if (!EnsurePm(part.pm[0], t[0].width, t[0].height, cin))
			return false;
		for (uint32_t i = 1; i < 8; i++)
			if (!EnsurePm(part.pm[i], t[1].width, t[1].height, cout))
				return false;
		return true;
	}

	bool RepackCudaFlow(ID3D12GraphicsCommandList* list, Part& part, uint32_t cin, uint32_t cout)
	{
		CudaLayerShape layers[7];
		for (uint32_t i = 1; i < 8; i++)
			layers[i - 1] = { i, i == 1 ? cin : cout, cout, i != 1, false };
		return RepackCuda(list, part, layers);
	}

	// False: a launch was refused. firstOnly: tensors[7] keeps what it had (the refinement net's reuse)
	bool RecordCudaFlow(ID3D12GraphicsCommandList* list, Part& part, const CudaPick& down, const CudaPick& same, uint32_t cin,
		const std::vector<uint32_t>* const k[Layers], const std::vector<Capture>& c, bool firstOnly = false)
	{
		const auto& t = part.tensors;
		const auto& pm = part.pm;
		const uint32_t w = t[1].width, h = t[1].height, cout = t[1].channels;
		if (!Launch(list, CudaToPm, PortCuda::Convert(false, t[0].width, t[0].height, cin, t[0].padded, t[0].rows, pm[0].padded,
			Address(t[0]), Address(pm[0]), CudaToPm.warps)))
			return false;
		for (uint32_t i = 1; i < (firstOnly ? 2u : 8u); i++)
		{
			const CudaPick& pick = i == 1 ? down : same;
			if (!Launch(list, pick.spec, PortCuda::Conv(*pick.variant, w, h, pm[i - 1].padded, pm[i].padded, Address(pm[i - 1]),
				Address(part.cudaWeights[i]), Address(part.cudaParams[i]), Address(pm[i]),
				pick.spec.warps, pick.pl, { (*k[i])[9], (*k[i])[10], int32_t(c[i].shader->clamp), 0 })))
				return false;
		}
		for (const uint32_t i : { 1u, 7u })
			if (!(firstOnly && i == 7) && !Launch(list, CudaFromPm, PortCuda::Convert(true, w, h, cout, t[i].padded, t[i].rows, pm[i].padded, Address(pm[i]),
				Address(t[i]), CudaFromPm.warps)))
				return false;
		return true;
	}

	// XeFG's weights of the coarse net -> the port's layouts, on the GPU, once, in the game's list ahead of the chain
	bool RepackCoarse(ID3D12GraphicsCommandList* list, const std::vector<Capture>& c, bool k32)
	{
		Profile::Part profilePart("repack");
		auto& part = port.coarse;
		for (uint32_t i = 0; i < Layers; i++)
		{
			const auto& l = c[i];
			const auto w = Descriptor(l, Srv, i == 8 ? 2 : 1);
			const auto bias = Descriptor(l, Srv, i == 8 ? 3 : 2);
			const auto neg = Descriptor(l, Srv, 3);
			if (!w.ptr || !bias.ptr || (i < 8 && !neg.ptr))
				return false;

			const uint32_t cout = i == 0 ? 128 : i == 8 ? 20 : 224, chunks = i == 1 ? 7 : 14;
			// The 3x3 convs' tiles: 9 taps of 16 bytes per chunk and output channel, or (k32) 6 steps of 32
			const uint64_t weightBytes = i == 0 ? 128 * 9 * 4 : i == 8 ? 20 * 56 * 4 :
				uint64_t(cout) * chunks * (k32 ? 6 * 32 : 9 * 16);
			if (!CreateLayer(part, i, weightBytes, i == 8 ? 20 * 4 : cout * 8))
				return false;

			const uint32_t dwords = uint32_t(weightBytes / 4);
			if (i == 0)
				Repack(list, K(PortRepack6468), part.weights[i].Get(), dwords, cout, 0, 0, w);
			else if (i == 8)
				Repack(list, K(PortRepackHead), part.weights[i].Get(), dwords, cout, 0, 0, w);
			else
				Repack(list, k32 ? K(PortRepackConvK32) : K(PortRepackConv), part.weights[i].Get(), dwords, cout, chunks,
					8, w);

			if (i == 8)
				Repack(list, K(PortRepackHeadBias), part.params[i].Get(), 20, 20, 0, 0, bias);
			else
				Repack(list, K(PortRepackParams), part.params[i].Get(), cout, cout, 0, 0, bias, neg);
		}
		ToRead(list, part, k32);
		return true;
	}

	// Controlled-loss reuse between evaluations (DeepReuse): a part, or the U-Net's deep layers, runs on one call of
	// every 2 to 6 and the others keep what it wrote last. The key is what has to stay the same for that output to be
	// there and fit: sizes, and for a part XeFG's output descriptor (the U-Net's deep tensors are the port's own). A new key runs it in full again, so a resize, or XeFG writing
	// a part's output to another texture each frame, never reads a stale or foreign buffer
	// The camera's rotation per real frame (change of its forward and right axes), from NetworkPort::Camera. Valid once
	// two frames with axes were seen
	struct CameraMotion
	{
		float forward[3]{}, right[3]{};
		float turn[6]{};
		bool axes = false, valid = false;
		uint64_t frame = 0;
		// valarck: the last 3 turns and their average, what reuse compares (Reuse::TurnSteps)
		float history[3][6]{};
		uint32_t turns = 0;
		float smooth[6]{};
	} cameraMotion;
	std::mutex cameraLock;

	// How far the rotation per frame (averaged over 3 real frames) may move from the one of the last full run for each
	// step reuse comes down (Reuse::TurnSteps): DLSSG_TO_XEFG_REUSE_MOTION, in units of the axes' change per frame
	// (about radians, 0.01 is ~16 px a frame at 2560 wide and 90 degrees), 0.01 by default, 0 never
	float ReuseMotionLimit()
	{
		return Plugin::options.reuseMotion;
	}

	// valarck: counts the pairs of real frames XeFG evaluated, one per Begin of a pair's first generated
	// frame (every Begin at 2X). Staggered reuses (Plugin::Options::reuseStagger) place their full runs by it
	std::atomic_uint64_t pairTick = 0;

	struct Reuse
	{
		const char* name;
		const std::atomic<int32_t>* setting; // Plugin::options' N, changeable while the game runs
		// Staggered, this reuse runs in full on the pairs whose pairTick + phase is a
		// multiple of N, so that the reuses' full runs fall on different real frames instead of all on the same one
		uint32_t phase = 0;
		bool read = false, staggered = false;
		uint32_t every = 1, calls = 0, changes = 0;
		uint64_t key = 0, lastFull = 0;
		uint64_t seen = 0; // the last pair this was asked in
		bool full = false;
		float turn[6]{};    // the camera's turn per frame at the last full run
		uint32_t forced = 0, skipped = 0, evaluated = 0;

		// valarck: how many steps the reuse comes down because the camera turns differently than at the last full run
		// (the reused outputs would place things wrong): one per ReuseMotionLimit() of change, on the turn averaged
		// over the last 3 real frames so that uneven mouse movement doesn't count. Gradual, and
		// only where the ghosting would be noticeable
		uint32_t TurnSteps()
		{
			std::scoped_lock guard(cameraLock);
			const float step = ReuseMotionLimit();
			if (!cameraMotion.valid || step <= 0.0f)
				return 0;
			float d = 0.0f;
			for (int i = 0; i < 6; i++)
				d = (std::max)(d, std::abs(cameraMotion.smooth[i] - turn[i]));
			return uint32_t((std::min)(d / step, 8.0f));
		}

		void FullRun()
		{
			std::scoped_lock guard(cameraLock);
			std::copy(std::begin(cameraMotion.smooth), std::end(cameraMotion.smooth), turn);
		}

		// Nothing kept may be reused: the next evaluation runs in full
		void Reset() { full = false; }

		bool Due(uint64_t now)
		{
			const bool reused = DueInner(now);
			if (every > 1 && ++evaluated == 1000)
			{
				Log::Info("Reuse: {}: {} of 1000 evaluations reused, {} run in full sooner for the camera's turns", name,
					skipped, forced);
				evaluated = skipped = forced = 0;
			}
			if (reused)
				skipped++;
			return reused;
		}

		bool DueInner(uint64_t now)
		{
			const int32_t n = setting->load();
			const uint32_t wanted = n >= 2 && n <= 6 ? uint32_t(n) : 1;
			const bool stagger = Plugin::options.reuseStagger;
			if (!read || wanted != every || stagger != staggered)
			{
				// A new N, or staggering switched, starts with a full run
				read = true;
				every = wanted, full = false, staggered = stagger;
				if (every > 1 && staggered)
					Log::Info("Reuse: {} runs on 1 of every {} evaluations, staggered (on pairs {} of every {})", name,
						every, (every - phase % every) % every, every);
				else
					Log::Info("Reuse: {} runs on 1 of every {} evaluations", name, every);
			}
			if (every <= 1)
			{
				full = false;
				return false;
			}

			const uint64_t tick = pairTick;
			// XeFG's own shaders ran it in some pair since, while kernels were created: what's kept is older than N says
			if (tick - std::exchange(seen, tick) > 1)
				full = false;
			if (!full || key != now)
			{
				if (full && ++changes == 64)
					Log::Info("Reuse: {} keeps changing its buffers, it runs every time", name);
				full = true, key = now, calls = 0, lastFull = tick;
				FullRun();
				return false;
			}
			if (staggered)
			{
				// The full runs on this reuse's own pairs. A pair evaluated twice reuses what its first
				// evaluation ran; after a realignment the first own pair comes within N, which re-phases it
				const uint64_t since = tick - lastFull;
				if (since == 0)
					return true;
				bool run = (tick + phase) % every == 0;
				if (!run)
				{
					// Sooner for the camera's turns, as below
					const uint32_t steps = since < every ? TurnSteps() : 0;
					const uint32_t allowed = every > steps ? every - steps : 1;
					run = since >= allowed;
					if (run && steps)
						forced++;
				}
				if (!run)
					return true;
				lastFull = tick;
				FullRun();
				return false;
			}
			// Every N evaluations a full run; sooner, down to every one, the more the camera's turn changed
			const uint32_t steps = ++calls < every ? TurnSteps() : 0;
			const uint32_t allowed = every > steps ? every - steps : 1;
			if (calls >= allowed)
			{
				if (calls < every)
					forced++;
				calls = 0;
				FullRun();
			}
			return calls != 0;
		}
	};

	// DLSSG_TO_XEFG_DEEP_REUSE: keep the output of layer 6 between full runs.
	// One per generated frame position of a pair (DeepSlots)
	// Staggered: the coarse net's full runs on phase 0, the refinement net's on 1, these on 2 onward
	Reuse deepReuse[] = { { "the fusion U-Net's deep layers", &Plugin::options.deepReuse, 2 },
		{ "the fusion U-Net's deep layers (2nd frame of a pair)", &Plugin::options.deepReuse, 3 },
		{ "the fusion U-Net's deep layers (3rd frame of a pair)", &Plugin::options.deepReuse, 4 },
		{ "the fusion U-Net's deep layers (4th frame of a pair)", &Plugin::options.deepReuse, 5 },
		{ "the fusion U-Net's deep layers (5th frame of a pair)", &Plugin::options.deepReuse, 6 } };
	static_assert(std::size(deepReuse) == DeepSlots);

	// What a reused output depends on besides the sizes: the interpolation time the nets get (a chosen one, or with
	// unshared flow nets at 3X and up each frame position's own) must be the same
	uint64_t TimeKey(const Recording& r, bool position)
	{
		uint32_t bits = 0;
		std::memcpy(&bits, &r.time, sizeof(bits));
		return (uint64_t(bits) << 8) | (position ? r.slot + 1 : 0);
	}
	// DLSSG_TO_XEFG_COARSE_REUSE: the coarse flow net but its head (its 1/64 flows, which the refinement net corrects)
	Reuse coarseReuse{ "the coarse flow net", &Plugin::options.coarseReuse, 0 };
	// DLSSG_TO_XEFG_REFINE_REUSE: the refinement flow net's 3x3 convs at 1/8 but the first (stride 2) one; its input
	// layer, that conv and its head (on the reused last output + the fresh first one) run every time
	Reuse refineReuse{ "the refinement flow net's deep convs", &Plugin::options.refineReuse, 1 };

	// Set by NetworkPort::ResetReuse (a reset, a skipped pair, a new XeFG context, another multiplier): every reused
	// part runs in full next, so nothing from before it is shown
	std::atomic_bool reuseReset = false;

	void ApplyReuseReset()
	{
		if (!reuseReset.exchange(false))
			return;
		for (auto& deep : deepReuse)
			deep.Reset();
		coarseReuse.Reset();
		refineReuse.Reset();
	}

	// On reuse, layer 7 reads the cached output of 6 and the current output of 1.
	// Layers 2-5 only feed the cached branch, so none of their work reaches the output.
	constexpr uint32_t DeepFirst = 2, DeepLast = 6;

	uint64_t Mix(uint64_t a, uint64_t b) { return (a ^ b) * 0x100000001b3ull + (a >> 29); }

	void PrepareProducts(ID3D12GraphicsCommandList* list, ID3D12Device* device); // below, with the U-Net

	// The captured coarse net, the port's way. Failed: nothing recorded
	Result RecordCoarse(Recording& r)
	{
		Profile::Part profilePart("coarse");
		// Before any descriptor offset: it sets the descriptor size
		ComPtr<ID3D12Device> device;
		if (FAILED(r.list->GetDevice(IID_PPV_ARGS(&device))) || !PrepareNetwork(device.Get()))
			return Result::Failed;

		const auto& c = r.captured;
		const std::vector<uint32_t>* k[Layers];
		const auto features = Descriptor(c[0], Srv, 0);
		const auto flow = Descriptor(c[8], Uav, 0);
		if (!AllConstants(c, k, { 12, 11, 11, 11, 11, 11, 11, 11, 9 }) || !features.ptr || !flow.ptr)
			return Result::Failed;

		const auto& k0 = *k[0];
		const uint32_t w0 = k0[4], h0 = k0[5], w1 = (*k[1])[4], h1 = (*k[1])[5];
		// Reused: the stem and the 3x3 convs are left out, the head runs on their last outputs t[7] and t[1] (the
		// port's own buffers) into this evaluation's flow buffer, which XeFG alternates between frames
		const bool reuse = Repacked(port.coarse, r.path) && (r.path != Path::Cuda || port.coarse.cudaRepacked) &&
			port.coarse.tensors[7].width == w1 &&
			port.coarse.tensors[7].height == h1 &&
			(ApplyReuseReset(), coarseReuse.Due(Mix(Mix(Mix(w0, h0), Mix(w1, h1)), TimeKey(r, !r.pair && r.slots > 1))));
		const int sizeClass = CoarseSizeClass(w1);
		// Upstream's until the faster one is compiled. Settled once for the whole net: DotConv is asked several times
		port.fastCoarse = r.path == Path::DotProduct && FastNetworks() &&
			Ready(device.Get(), { { FlowConvs()[0].blob, FlowConvs()[0].size } });
		if (r.path == Path::DotProduct && !port.dxilDots && FastUNet())
			PrepareProducts(r.list, device.Get());
		const bool cuda = r.path == Path::Cuda;
		const bool early = Early(r.path);
		const CudaPick* const pickDown = cuda ? &Pick(CudaLayer::CoarseDown, sizeClass) : nullptr;
		const CudaPick* const pickConv = cuda ? &Pick(CudaLayer::CoarseConv, sizeClass) : nullptr;
		const Blob convDown = cuda ? C(pickDown->spec) : ConvBlob(r.path, ConvKind::Stride2In112, sizeClass, early);
		const auto* aco = r.allowAco ? PickAco(device.Get(), r.path, sizeClass) : nullptr;
		const Blob conv = cuda ? C(pickConv->spec) : ConvBlob(r.path, ConvKind::In224, sizeClass, early);
		const bool k32 = K32(r.path);
		std::vector<Blob> wanted = { B(PortCoarseIn), B(PortCoarseHead), B(PortRepack6468),
			k32 ? B(PortRepackConvK32) : B(PortRepackConv), B(PortRepackParams), B(PortRepackHead),
			B(PortRepackHeadBias), convDown, conv };
		if (cuda)
			wanted.insert(wanted.end(), { C(CudaToPm), C(CudaFromPm), C(CudaRepackW), C(CudaRepackP) });
		if (!Ready(device.Get(), wanted))
			return Result::NotReady;

		auto& part = port.coarse;
		auto& t = part.tensors;
		if (!EnsureTensor(t[0], w0, h0, 128))
			return Result::Failed;
		for (uint32_t i = 1; i < 8; i++)
			if (!EnsureTensor(t[i], w1, h1, 224))
				return Result::Failed;
		// The stride 2 conv reads 112 of the first tensor's 128 channels
		if (cuda && (port.cudaFailed || !EnsureFlowPm(part, 112, 224)))
			return CudaOff("creating the CUDA kernels' tensors");

		auto list = r.list;
		if (!Repacked(part, r.path) && !RepackCoarse(list, c, k32))
			return Result::Failed;
		if (cuda && !CudaRepackDue(part))
			return Result::NotReady;
		if (cuda && !part.cudaRepacked && !RepackCudaFlow(list, part, 112, 224))
			return CudaOff("repacking the weights for the CUDA kernels");

		if (!part.logged)
		{
			part.logged = true;
			Log::Info("Network port ({}): coarse flow net {}x{} -> {}x{} -> {}x{} on the port's kernels",
				PathName(r.path), k0[2], k0[3], w0, h0, w1, h1);
		}

		UavBarrier(list);

		// RADV compares the complete network, including stages shared by both paths.
		const bool radv = aco && !reuse;
		if (radv)
		{
			const uint64_t key = 1u | (r.slots << 1) | (r.pair ? 16u : 0u) | (port.fastCoarse ? 32u : 0u);
			if (!port.coarseTest.Begin(port.device, list, w1, h1, r.slot, "RADV coarse", "regular", "dedicated", nullptr, key))
				aco = nullptr;
		}

		// RDNA 3 and 4: the whole net on Overclockers' kernels, measured as a whole. Its input layer, its convs and its head
		std::vector<Overclockers::Pass> passes;
		const Overclockers::Tables inTables{ { features } }, headTables{ { {}, {}, {}, flow } };
		const uint32_t c0[12] = { w0, h0, t[0].padded, k0[9], k0[10], k0[2], k0[3], k0[6], k0[7], k0[11],
			c[0].shader->clamp, 0 };
		const auto& kh = *k[8];
		const uint32_t ch[12] = { t[7].width, t[7].height, kh[2], kh[7], kh[8], t[7].padded, t[1].padded,
			c[8].shader->clamp, 0, 0, 0, 0 };
		auto& passCheck = port.acoChecks.nets[AcoCoarseNet];
		bool passesChecked = false, passesReady = false, passesOn = false;
		if (r.allowAco && port.newAco && AcoMatrices(r.path) && !port.acoFlowRejected[0])
		{
			passes.push_back(Overclockers::CoarseIn(port.acoTarget, c0, MemoryOf(part.weights[0].Get()), MemoryOf(part.params[0].Get()),
				MemoryOf(t[0].buffer.Get())));
			for (uint32_t i = 1; i < 8; i++)
				passes.push_back(FlowPass(part, k, c, i));
			passes.push_back(Overclockers::CoarseHead(port.acoTarget, ch, MemoryOf(t[7].buffer.Get()), MemoryOf(t[1].buffer.Get()),
				MemoryOf(part.weights[8].Get()), MemoryOf(part.params[8].Get())));
			const auto& test = port.coarseTest.trial;
			passesChecked = passCheck.Configure(uint64_t(w1) << 32 | uint64_t(h1) << 8 | 6, 8 * AcoRounds);
			if (passesChecked && (!test.Settled(w1, h1) || test.selected))
			{
				const auto state = PreparePasses(reuse ? std::span(passes).last(1) : std::span(passes));
				passesReady = state == NativeState::Ready;
				port.acoFlowRejected[0] = state == NativeState::Failed;
			}
			if (passesReady && !reuse)
				passesOn = port.coarseTest.Begin(port.device, list, w1, h1, r.slot, "coarse", "DXIL", "ACO") != 0;
			else if (passesReady)
				passesOn = test.Settled(w1, h1) && test.selected; // only the head runs, which isn't measured
		}

		std::function<void()> compare; // ACO's kernels with the regular ones, once the frame has all it needs
		if (passesOn && !reuse)
		{
			RunPass(list, passes[0], inTables);
			for (uint32_t i = 1; i < 8; i++)
				RunPass(list, passes[i]);
			compare = [&]
				{
					WatchFlow(list, AcoCoarseNet, Aco22::Flow::Small, part, r.path, K(conv.data), Config(r.path, ConvKind::In224, sizeClass), k, c);
				};
		}
		else if (!reuse)
		{
		// 6468: features + t -> 128 channels
		Use(list, K(PortCoarseIn));
		setConstants(list, 0, 12, c0, 0);
		setTable(list, 1, features);
		setSrv(list, 2, part.weights[0]->GetGPUVirtualAddress());
		setSrv(list, 3, part.params[0]->GetGPUVirtualAddress());
		setUav(list, 4, t[0].buffer->GetGPUVirtualAddress());
		dispatch(list, (w0 * h0 + 63) / 64, 128 / 16, 1);
		UavBarrier(list);

		// 11764 and 12068 x6: 3x3 convs on wave matrices, dot products or CUDA kernels
		if (cuda && !RecordCudaFlow(list, part, *pickDown, *pickConv, 112, k, c))
			return CudaOff("a launch");
		const auto kind = sizeClass == 0 ? Aco22::Flow::Small : sizeClass == 1 ? Aco22::Flow::Medium : Aco22::Flow::Large;
		const auto& test = port.coarseTest.trial;
		const bool offered = r.allowAco && port.newAco && port.acoTarget.object && port.dxilDots && port.fastCoarse &&
			!AcoRejected(kind);
		// Neither measured nor used until it has written the same bytes here
		const bool checked = offered && port.acoChecks.nets[AcoCoarseNet].Configure(
			uint64_t(w1) << 32 | uint64_t(h1) << 8 | (uint64_t(kind) + 1), 6 * AcoRounds);
		bool later = false;
		const bool native = checked && (!test.Settled(w1, h1) || test.selected) && PrepareFlow(kind, part, k, c, later);
		unsigned pick = 0;
		for (uint32_t i = 1; i < 8 && !cuda; i++)
		{
			if (native && i == 2)
				pick = port.coarseTest.Begin(port.device, list, w1, h1, r.slot, "coarse", "DXIL", "ACO");
			RecordConv(list, r.path, K(i == 1 ? convDown.data : aco ? aco->conv.blob : conv.data),
				i != 1 && aco ? AcoConfig(*aco) : Config(r.path, i == 1 ? ConvKind::Stride2In112 : ConvKind::In224, sizeClass), t[i - 1], t[i],
				part.weights[i].Get(), part.params[i].Get(), (*k[i])[9], (*k[i])[10], c[i].shader->clamp,
				pick ? port.aco[6 + i - 2].get() : nullptr);
		}
		if (offered && !checked && !cuda)
			compare = [&, kind] { RehearseFlow(list, AcoCoarseNet, 2 + port.acoChecks.nets[AcoCoarseNet].Step() % 6, 6, kind, part, k, c); };
		else if (pick)
			compare = [&, kind]
				{
					WatchFlow(list, AcoCoarseNet, kind, part, r.path, K(conv.data), Config(r.path, ConvKind::In224, sizeClass), k, c);
				};
		if (native)
			port.coarseTest.timer.End(list);
		if (passes.empty())
			port.acoCoarse = native && port.coarseTest.trial.selected != 0;
		}
		// Not used or measured until each layer has written the same bytes here. The head writes XeFG's own buffer and isn't compared
		if (!passes.empty() && !passesChecked && !reuse)
		{
			const uint32_t i = passCheck.Step() % 8;
			CheckPass(list, AcoCoarseNet, i, t[i], (std::max)(TensorBytes(t[0]), TensorBytes(t[1])), passes[i], i ? Overclockers::Tables{} : inTables);
		}

		// 6972: head on (last + first 224-channel tensor) -> XeFG's flow buffer
		if (passesOn)
			RunPass(list, passes[8], headTables);
		else
		{
		Use(list, K(PortCoarseHead));
		setConstants(list, 0, 12, ch, 0);
		setUav(list, 1, t[7].buffer->GetGPUVirtualAddress());
		setUav(list, 2, t[1].buffer->GetGPUVirtualAddress());
		setSrv(list, 3, part.weights[8]->GetGPUVirtualAddress());
		setSrv(list, 4, part.params[8]->GetGPUVirtualAddress());
		setTable(list, 5, flow);
		dispatch(list, kh[2] / 2 * t[7].height, 1, 1);
		UavBarrier(list);
		}
		if (!passes.empty() && !reuse)
		{
			if (passesReady)
				port.coarseTest.timer.End(list);
			port.acoCoarse = passesReady && port.coarseTest.trial.selected != 0;
		}
		if (compare)
			compare();
		if (radv)
		{
			port.coarseTest.timer.End(list);
			if (port.coarseTest.trial.selected)
				Plugin::acoStatus.fetch_or(1u);
			else
				Plugin::acoStatus.fetch_and(~1u);
		}
		return Result::Done;
	}

	// XeFG's weights of the refinement net's layers 0..7 -> the port's layouts (5860 reads XeFG's own)
	bool RepackRefine(ID3D12GraphicsCommandList* list, const std::vector<Capture>& c, bool k32)
	{
		Profile::Part profilePart("repack");
		auto& part = port.refine;
		for (uint32_t i = 0; i < 8; i++)
		{
			const auto w = Descriptor(c[i], Srv, 1), bias = Descriptor(c[i], Srv, 2), neg = Descriptor(c[i], Srv, 3);
			if (!w.ptr || !bias.ptr || !neg.ptr)
				return false;

			const uint32_t cout = i == 0 ? 32 : 64, chunks = i == 1 ? 2 : 4;
			const uint64_t weightBytes = i == 0 ? cout * 10 * 8 : uint64_t(cout) * chunks * (k32 ? 6 * 32 : 9 * 16);
			// The 16x32x8 input kernel's last A row reads 16 bytes past 16432's weights
			if (!CreateLayer(part, i, weightBytes + (i == 0 ? 16 : 0), cout * 8))
				return false;

			if (i == 0)
				Repack(list, K(PortRepack16432), part.weights[i].Get(), uint32_t(weightBytes / 4), cout, 0, 0, w);
			else
				Repack(list, k32 ? K(PortRepackConvK32) : K(PortRepackConv), part.weights[i].Get(),
					uint32_t(weightBytes / 4), cout, chunks, 16, w);
			Repack(list, K(PortRepackParams), part.params[i].Get(), cout, cout, 0, 0, bias, neg);
		}
		ToRead(list, part, k32);
		return true;
	}

	// The captured refinement net, the port's way. Failed: nothing recorded
	Result RecordRefine(Recording& r)
	{
		Profile::Part profilePart("refine");
		ComPtr<ID3D12Device> device;
		if (FAILED(r.list->GetDevice(IID_PPV_ARGS(&device))) || !PrepareNetwork(device.Get()))
			return Result::Failed;

		const auto& c = r.captured;
		const std::vector<uint32_t>* k[Layers];
		const auto flow = Descriptor(c[0], Srv, 0), features = Descriptor(c[0], Srv, 4);
		const auto headWeights = Descriptor(c[8], Srv, 2), headBias = Descriptor(c[8], Srv, 3);
		const auto out = Descriptor(c[8], Uav, 0);
		if (!AllConstants(c, k, { 12, 11, 11, 11, 11, 11, 11, 11, 9 }) || !flow.ptr || !features.ptr ||
			!headWeights.ptr || !headBias.ptr || !out.ptr)
			return Result::Failed;

		const auto& k0 = *k[0];
		const uint32_t w0 = k0[4], h0 = k0[5], w1 = (*k[1])[4], h1 = (*k[1])[5];
		for (uint32_t i = 2; i < 8; i++)
			if ((*k[i])[4] != w1 || (*k[i])[5] != h1)
				return Result::Failed;

		const int sizeClass = RefineSizeClass(w1);
		const bool k32 = K32(r.path);
		// As the coarse net's
		port.fastRefine = r.path == Path::DotProduct && FastNetworks() && Ready(device.Get(),
			{ { FlowConvs()[1].blob, FlowConvs()[1].size }, { FlowConvs()[2].blob, FlowConvs()[2].size } });
		// The CUDA path's input layer is the dot product one
		const bool cuda = r.path == Path::Cuda, dotIn = r.path == Path::DotProduct || cuda;
		const Blob in = r.path == Path::LinAlg ? LinAlgRefineIn() : r.path == Path::CooperativeMatrix ? CoopRefineIn()
			: dotIn ? B(PortRefineInDot) : RefineInBlob();
		const bool early = Early(r.path);
		const CudaPick* const pickDown = cuda ? &Pick(CudaLayer::RefineDown, sizeClass) : nullptr;
		const CudaPick* const pickConv = cuda ? &Pick(CudaLayer::RefineConv, sizeClass) : nullptr;
		const Blob convDown = cuda ? C(pickDown->spec) : ConvBlob(r.path, ConvKind::Stride2In32, sizeClass, early);
		const auto* aco = r.allowAco ? PickAco(device.Get(), r.path, 3) : nullptr;
		const Blob conv = cuda ? C(pickConv->spec) : ConvBlob(r.path, ConvKind::In64, sizeClass, early);
		std::vector<Blob> wanted = { B(PortRefineHead), B(PortRepack16432), k32 ? B(PortRepackConvK32) : B(PortRepackConv),
			B(PortRepackParams), in, convDown, conv };
		if (cuda)
			wanted.insert(wanted.end(), { C(CudaToPm), C(CudaFromPm), C(CudaRepackW), C(CudaRepackP) });
		if (!Ready(device.Get(), wanted))
			return Result::NotReady;

		auto& part = port.refine;
		auto& t = part.tensors;
		if (!EnsureTensor(t[0], w0, h0, 32))
			return Result::Failed;
		for (uint32_t i = 1; i < 8; i++)
			if (!EnsureTensor(t[i], w1, h1, 64))
				return Result::Failed;
		if (cuda && (port.cudaFailed || !EnsureFlowPm(part, 32, 64)))
			return CudaOff("creating the CUDA kernels' tensors");

		auto list = r.list;
		const bool wasRepacked = Repacked(part, r.path);
		if (!wasRepacked && !RepackRefine(list, c, k32))
			return Result::Failed;
		if (cuda && !CudaRepackDue(part))
			return Result::NotReady;
		if (cuda && !part.cudaRepacked && !RepackCudaFlow(list, part, 32, 64))
			return CudaOff("repacking the weights for the CUDA kernels");

		// Reused: convs 2 to 7 are left out, the head takes their last output t[7] (the port's own buffer, written by
		// nothing else) and this evaluation's t[1]. Same key and protections as the coarse net's
		ApplyReuseReset();
		const bool reuse = wasRepacked &&
			refineReuse.Due(Mix(Mix(Mix(w0, h0), Mix(w1, h1)), TimeKey(r, !r.pair && r.slots > 1))) && port.refineKept;

		if (!part.logged)
		{
			part.logged = true;
			Log::Info("Network port ({}): refinement flow net {}x{} -> {}x{} on the port's kernels",
				PathName(r.path), w0, h0, w1, h1);
		}

		UavBarrier(list);

		// RADV compares the complete network, including stages shared by both paths.
		const bool radv = aco && !reuse;
		if (radv)
		{
			const uint64_t key = 1u | (r.slots << 1) | (r.pair ? 16u : 0u) | (port.fastRefine ? 32u : 0u);
			if (!port.refineTest.Begin(port.device, list, w1, h1, r.slot, "RADV refinement", "regular", "dedicated", nullptr, key))
				aco = nullptr;
		}

		uint32_t c0[16] = {};
		std::copy_n(k0.begin(), 12, c0);
		c0[12] = t[0].padded, c0[13] = (w0 + 15) / 16;
		const auto& kh = *k[8];
		uint32_t ch[16] = {};
		std::copy_n(kh.begin(), (std::min)(kh.size(), size_t(12)), ch);
		// XeFG's threads: 8 x 8 per group of its dispatch
		const uint32_t gx = c[8].groups[0] * 8, gy = c[8].groups[1] * 8;
		ch[12] = t[7].padded, ch[13] = t[1].padded, ch[14] = h1, ch[15] = gx | gy << 16;

		// RDNA 3 and 4: the whole net on Overclockers' kernels, measured as a whole. Layer 7 and the head are one kernel where their
		// grids are the same. It only writes layer 7's output too when a reused run may read it
		std::vector<Overclockers::Pass> passes; // of this run, in their order. The last one is the head
		const Overclockers::Tables inTables{ { flow, features } }, headTables{ { headWeights, headBias, {}, out } };
		auto& passCheck = port.acoChecks.nets[AcoRefineNet];
		bool passesChecked = false, passesReady = false, passesOn = false, fused = false;
		const bool keep = Plugin::options.refineReuse > 1;
		const auto fusedPass = [&](bool kept)
			{
				return Overclockers::RefineFused(port.acoTarget, TensorOf(t[6]), TensorOf(t[1]), TensorOf(t[7]), kept,
					MemoryOf(part.weights[7].Get()), MemoryOf(part.params[7].Get()), (*k[7])[9], (*k[7])[10], c[7].shader->clamp, ch);
			};
		if (r.allowAco && port.newAco && AcoMatrices(r.path) && !port.acoFlowRejected[1])
		{
			fused = !reuse && Overclockers::Fuses(TensorOf(t[7]), ch, gx, gy);
			passes.push_back(Overclockers::RefineIn(port.acoTarget, c0, MemoryOf(part.weights[0].Get()), MemoryOf(part.params[0].Get()),
				MemoryOf(t[0].buffer.Get())));
			for (uint32_t i = 1; i < (reuse ? 2u : fused ? 7u : 8u); i++)
				passes.push_back(FlowPass(part, k, c, i));
			passes.push_back(fused ? fusedPass(keep) :
				Overclockers::RefineHead(port.acoTarget, ch, MemoryOf(t[7].buffer.Get()), MemoryOf(t[1].buffer.Get())));
			const auto& test = port.refineTest.trial;
			passesChecked = passCheck.Configure(uint64_t(w1) << 32 | uint64_t(h1) << 8 | 1, 8 * AcoRounds);
			const bool measured = test.Settled(w1, h1);
			if (passesChecked && (!measured || test.selected))
			{
				const auto state = PreparePasses(passes);
				passesReady = state == NativeState::Ready;
				port.acoFlowRejected[1] = state == NativeState::Failed;
			}
			if (passesReady && !reuse)
				passesOn = port.refineTest.Begin(port.device, list, w1, h1, r.slot, "refinement", "DXIL", "ACO") != 0;
			else if (passesReady)
				passesOn = measured && test.selected;
			if (!reuse)
				Plugin::options.acoDxStatus = (passesReady && test.selected) || port.acoCoarse ? 1 : !test.Settled(w1, h1) ? 3 : 0;
		}
		if (!reuse)
			port.refineKept = !passesOn || !fused || keep;
		if (passesOn)
		{
			for (size_t i = 0; i < passes.size(); i++)
				RunPass(list, passes[i], !i ? inTables : i + 1 == passes.size() ? headTables : Overclockers::Tables{});
			if (!reuse)
			{
				port.refineTest.timer.End(list);
				// Layer 7 only where it was written
				WatchFlow(list, AcoRefineNet, Aco22::Flow::Small, part, r.path, K(conv.data), Config(r.path, ConvKind::In64, sizeClass), k, c,
					port.refineKept ? 6 : 5);
			}
			return Result::Done;
		}

		// 16432: warped features + 1/4 flow + t -> 32 channels, on wave matrices or (one thread per pixel and 16
		// channels) dot products
		Use(list, K(in.data));
		setConstants(list, 0, 16, c0, 0);
		setTable(list, 1, flow);
		setTable(list, 2, features);
		setSrv(list, 3, part.weights[0]->GetGPUVirtualAddress());
		setSrv(list, 4, part.params[0]->GetGPUVirtualAddress());
		setUav(list, 5, t[0].buffer->GetGPUVirtualAddress());
		if (r.path == Path::AmdIntrinsics)
			setUav(list, 6, port.magic->GetGPUVirtualAddress());
		if (dotIn)
			dispatch(list, (w0 * h0 + 63) / 64, 32 / 16, 1);
		else
			dispatch(list, (c0[13] * h0 + 3) / 4, 1, 1);
		UavBarrier(list);

		// 20336 and 20832 x6
		if (cuda && !RecordCudaFlow(list, part, *pickDown, *pickConv, 32, k, c, reuse))
			return CudaOff("a launch");
		// Use the same decision for all six layers. Only replace a ready DXIL path.
		const bool requested = r.allowAco && port.acoTarget.object != nullptr;
		const bool eligible = requested && !reuse && port.fastRefine && port.dxilDots && conv.data == TunedRefineConvDxil;
		auto& test = port.refineTest.trial;
		const bool settled = test.Settled(w1, h1);
		// Neither is measured nor used until both have written the same bytes here. Steps: ACO64's six layers, then ACO256's
		constexpr uint32_t steps = 12;
		auto& check = port.acoChecks.nets[AcoRefineNet];
		const auto offers = [](Aco22::Flow kind) { return !AcoRejected(kind) && (kind != Aco22::Flow::Refine || port.newAco); };
		const bool checked = eligible && check.Configure(uint64_t(w1) << 32 | uint64_t(h1) << 8 | 1, steps * AcoRounds);
		const auto checking = [&]
			{ return check.Step() % 12 < 6 ? Aco22::Flow::Refine : Aco22::Flow::Legacy; };
		for (uint32_t n = 0; eligible && !check.Passed() && n < steps * AcoRounds && !offers(checking()); n++)
			if (check.Skip(); check.Passed())
				LogAcoPassed(AcoRefineNet);
		// Separate immutable sets. After calibration, only refresh the selected tables.
		bool later = false;
		bool tuned = checked && port.newAco && (!settled || test.selected == 1) &&
			PrepareFlow(Aco22::Flow::Refine, part, k, c, later);
		bool wide = checked && !later && (!settled || test.selected == 2 || (test.selected == 1 && !tuned)) &&
			PrepareFlow(Aco22::Flow::Legacy, part, k, c, later);
		if (later)
			tuned = wide = false;
		unsigned pick = 0;
		for (uint32_t i = 1; i < (reuse ? 2u : 8u) && !cuda; i++)
		{
			if (i == 2 && (tuned || wide))
				pick = !tuned ? 2 : settled ? 1 : port.refineTest.Begin(port.device, list, w1, h1, r.slot, "refinement", "DXIL",
					"ACO64", wide ? "ACO256" : nullptr);
			RecordConv(list, r.path, K(i == 1 ? convDown.data : aco ? aco->conv.blob : conv.data),
				i != 1 && aco ? AcoConfig(*aco) : Config(r.path, i == 1 ? ConvKind::Stride2In32 : ConvKind::In64, sizeClass), t[i - 1], t[i],
				part.weights[i].Get(), part.params[i].Get(), (*k[i])[9], (*k[i])[10], c[i].shader->clamp,
				pick ? port.aco[(pick == 2 ? 12 : 0) + i - 2].get() : nullptr);
		}
		if (tuned)
			port.refineTest.timer.End(list);
		if (requested && !reuse)
		{
			const bool active = tuned ? port.refineTest.trial.selected != 0 : wide;
			Plugin::options.acoDxStatus = active || (port.acoCoarse && port.fastRefine) ? 1 :
				eligible && !settled && !tuned && !wide ? 3 : 0;
		}

		// As the coarse net's. The one with the head in it writes XeFG's flow too: the regular head, next, writes it again
		if (!passes.empty() && !passesChecked && !reuse)
		{
			const uint32_t i = passCheck.Step() % 8;
			CheckPass(list, AcoRefineNet, i, t[i], (std::max)(TensorBytes(t[0]), TensorBytes(t[1])), i == 7 && fused ? fusedPass(true) : passes[i],
				!i ? inTables : i == 7 && fused ? headTables : Overclockers::Tables{});
		}

		// 5860: head on (last + first 64-channel tensor) -> XeFG's flow buffer
		Use(list, K(PortRefineHead));
		setConstants(list, 0, 16, ch, 0);
		setUav(list, 1, t[7].buffer->GetGPUVirtualAddress());
		setUav(list, 2, t[1].buffer->GetGPUVirtualAddress());
		setTable(list, 3, headWeights);
		setTable(list, 4, headBias);
		setTable(list, 5, out);
		dispatch(list, (gx * (std::min)(kh[5] / 2, gy) * 4 + 63) / 64, 1, 1);
		UavBarrier(list);
		if (passesReady && !reuse)
			port.refineTest.timer.End(list);
		// The frame has all it needs
		if (eligible && !check.Passed() && !cuda)
			RehearseFlow(list, AcoRefineNet, 2 + check.Step() % 6, checking() == Aco22::Flow::Legacy ? 12 : 0, checking(), part, k, c);
		else if (pick)
			WatchFlow(list, AcoRefineNet, pick == 2 ? Aco22::Flow::Legacy : Aco22::Flow::Refine, part, r.path, K(conv.data),
				Config(r.path, ConvKind::In64, sizeClass), k, c);
		if (radv)
		{
			port.refineTest.timer.End(list);
			if (port.refineTest.trial.selected)
				Plugin::acoStatus.fetch_or(2u);
			else
				Plugin::acoStatus.fetch_and(~2u);
		}
		return Result::Done;
	}

	// The U-Net's layers: channels, kind, the layer whose output an up layer adds (-1: XeFG's input texture)
	enum class UNetKind : uint8_t { Pool, Conv, Up };

	struct UNetLayer
	{
		uint32_t cin, cout;
		UNetKind kind;
		int skip;
	};

	constexpr UNetLayer UNetDefs[UNetLayers] = {
		{ 16, 16, UNetKind::Pool, 0 }, { 16, 32, UNetKind::Pool, 0 }, { 32, 64, UNetKind::Pool, 0 },
		{ 64, 128, UNetKind::Pool, 0 }, { 128, 64, UNetKind::Conv, 0 }, { 64, 64, UNetKind::Up, 2 },
		{ 64, 32, UNetKind::Conv, 0 }, { 32, 32, UNetKind::Up, 1 }, { 32, 16, UNetKind::Conv, 0 },
		{ 16, 16, UNetKind::Up, 0 }, { 16, 16, UNetKind::Conv, 0 }, { 16, 16, UNetKind::Up, -1 },
	};

	// The layers' sizes from the input's: pooling halves (rounding up), up layers take their skip's
	void UNetSizes(uint32_t inW, uint32_t inH, uint32_t (&widths)[UNetLayers], uint32_t (&heights)[UNetLayers])
	{
		uint32_t w = inW, h = inH;
		for (uint32_t i = 0; i < UNetLayers; i++)
		{
			const auto& d = UNetDefs[i];
			if (d.kind == UNetKind::Pool)
				w = (w + 1) / 2, h = (h + 1) / 2;
			else if (d.kind == UNetKind::Up)
				w = d.skip < 0 ? inW : widths[d.skip], h = d.skip < 0 ? inH : heights[d.skip];
			widths[i] = w, heights[i] = h;
		}
	}

	// XeFG's constants hold each layer's input size for the pooling ones and the output size for the others
	bool UNetSizesMatch(const std::vector<uint32_t>* const (&k)[UNetLayers], const uint32_t (&widths)[UNetLayers],
		const uint32_t (&heights)[UNetLayers])
	{
		for (uint32_t i = 1; i < UNetLayers; i++) // the first one's is where they come from
		{
			const uint32_t of = UNetDefs[i].kind == UNetKind::Pool ? i - 1 : i;
			if ((*k[i])[0] != widths[of] || (*k[i])[1] != heights[of])
				return false;
		}
		return true;
	}

	// Guard against a future skip connection reading a stale intermediate on reuse.
	static_assert([] {
		for (uint32_t i = DeepLast + 1; i < UNetLayers; ++i)
		{
			const auto& d = UNetDefs[i];
			if (d.kind == UNetKind::Up && d.skip >= int(DeepFirst) && d.skip < int(DeepLast))
				return false;
		}
		return true;
	}(), "U-Net reuse would skip a required input");

	// XeFG's U-Net weights -> the port's tiles, its scales and biases -> one buffer per layer (scale, then bias)
	bool RepackUNet(ID3D12GraphicsCommandList* list, const std::vector<Capture>& c, bool k32)
	{
		Profile::Part profilePart("repack");
		auto& part = port.unet;
		for (uint32_t i = 0; i < UNetLayers; i++)
		{
			const auto w = Descriptor(c[i], Srv, 1), scale = Descriptor(c[i], Srv, 2), bias = Descriptor(c[i], Srv, 3);
			if (!w.ptr || !scale.ptr || !bias.ptr)
				return false;

			const auto& d = UNetDefs[i];
			const uint32_t dwords = d.cout * d.cin * (k32 ? 6 * 2 : 9) / 4;
			if (!CreateLayer(part, i, uint64_t(dwords) * 4, d.cout * 8))
				return false;

			Repack(list, k32 ? K(PortRepackUNetK32) : K(PortRepackUNet), part.weights[i].Get(), dwords, d.cout, d.cin, 0,
				w);
			Repack(list, K(PortRepackUNetParams), part.params[i].Get(), 2 * d.cout, d.cout, 0, 0, scale, bias);
		}
		ToRead(list, part, k32);
		return true;
	}

	// Gets the kernels of TunedProductsLayers ready to run. They have XeFG's weights in them, which only the GPU has: the port's are
	// copied once to where the CPU reads them, some recordings later, and the kernels are made and created. Nothing waits for it, and
	// if anything fails the kernels that read the weights from their buffers go on, which write the same bytes. With the coarse net,
	// before XeFG's warp: a copy or a new buffer makes a warp that D3D12OnVk holds go without its composition. Only SPIR-V: a DXIL
	// kernel can't be given the weights once it's compiled
	void PrepareProducts(ID3D12GraphicsCommandList* list, ID3D12Device* device)
	{
		constexpr uint32_t WaitRecordings = 60, MostRecordings = 600;
		auto& products = port.products;
		const auto& part = port.unet;
		const auto weightBytes = [](const TunedProductsLayer& l) { return uint64_t(l.cin) * l.cout * 9; };
		const auto paramWords = [](const TunedProductsLayer& l) { return uint64_t(l.cout) * 2; }; // scales, then biases
		const auto fail = [&](const char* what)
			{
				products.state = Products::Failed;
				Log::Warn("Network port: the U-Net's kernels with fewer products can't run ({}), the ones that read the weights do", what);
			};

		if (products.state == Products::Idle)
		{
			if (!part.repacked || part.k32) // other tiles
				return;
			uint64_t bytes = 0;
			for (const auto& l : TunedProductsLayers)
				bytes += weightBytes(l) + paramWords(l) * 4;
			if (!(products.weights = CreateBuffer(bytes, D3D12_HEAP_TYPE_READBACK)))
				return fail("no memory to read the weights");
			bytes = 0;
			for (const auto& l : TunedProductsLayers)
				for (const auto& [from, size] : { std::pair{ part.weights[l.layer].Get(), weightBytes(l) },
					std::pair{ part.params[l.layer].Get(), paramWords(l) * 4 } })
				{
					list->CopyBufferRegion(products.weights.Get(), bytes, from, 0, size);
					bytes += size;
				}
			products.state = Products::Reading;
		}
		else if (products.state == Products::Reading)
		{
			// The GPU has long done the copy by then. If it never did, the weights are still 0
			if (++products.recordings % WaitRecordings)
				return;
			const int8_t* data = nullptr;
			if (FAILED(products.weights->Map(0, nullptr, reinterpret_cast<void**>(const_cast<int8_t**>(&data)))))
				return fail("reading the weights");

			std::vector<uint32_t> params;
			std::vector<Job> jobs;
			for (size_t n = 0; n < std::size(TunedProductsLayers); n++)
			{
				const auto& l = TunedProductsLayers[n];
				if (std::all_of(data, data + weightBytes(l), [](int8_t w) { return !w; }))
				{
					if (products.recordings >= MostRecordings)
						fail("the weights never came");
					return;
				}
				auto lists = TunedProducts::MakeLists(data, l.cin, l.cout, l.layer == 0);
				data += weightBytes(l);

				auto& layer = products.layers[n];
				layer = { {}, params.size() * 4 };
				std::vector<float> scales(paramWords(l));
				std::memcpy(scales.data(), data, scales.size() * 4);
				data += scales.size() * 4;
				for (uint32_t i = 0; i < l.cout; i++)
					for (const float value : { scales[i] * 0.5f, scales[l.cout + i] })
						params.push_back(std::bit_cast<uint32_t>(value));
				for (const int32_t value : lists.start)
					params.push_back(uint32_t(value));

				const size_t slices = l.cout / 16, count = lists.products.size() / slices;
				for (uint32_t slice = 0; slice < slices; slice++)
				{
					auto code = count ? TunedProducts::Fill(l.code, slice, std::span(lists.products).subspan(slice * count, count)) :
						std::vector<uint32_t>{};
					if (code.empty())
						return fail("making them");
					layer.kernels.push_back(std::make_shared<const std::vector<uint32_t>>(std::move(code)));
					const auto& kept = layer.kernels.back();
					jobs.push_back({ generation, device, { reinterpret_cast<const uint8_t*>(kept->data()), kept->size() * 4 }, false,
						{ l.rootSignature.data(), l.rootSignature.size() }, kept });
				}
				if (Plugin::options.UseDedicatedAco() && D3D12OnVk::Rdna2Aco(device))
					products.acoWeights[n] = std::move(lists.products);
			}
			products.weights.Reset();

			void* upload = nullptr;
			products.params = CreateBuffer(params.size() * 4);
			products.upload = CreateBuffer(params.size() * 4, D3D12_HEAP_TYPE_UPLOAD);
			if (!products.params || !products.upload || FAILED(products.upload->Map(0, nullptr, &upload)))
				return fail("no memory for their parameters");
			std::memcpy(upload, params.data(), params.size() * 4);
			products.upload->Unmap(0, nullptr);
			if (!Enqueue(std::move(jobs)))
				return fail("starting the worker thread");
			products.state = Products::Creating;
		}
		else if (products.state == Products::Creating)
		{
			for (const auto& layer : products.layers)
				for (const auto& kernel : layer.kernels)
					if (!port.kernels.contains(reinterpret_cast<const uint8_t*>(kernel->data())))
						return;
			list->CopyBufferRegion(products.params.Get(), 0, products.upload.Get(), 0, products.params->GetDesc().Width);
			UavBarrier(list);
			products.state = Products::Ready;
			Log::Info("Network port: the U-Net's layers 0, 1, 2, 7, 9, 10 and 11 with fewer products, by XeFG's weights");
		}
	}

	// The second set shares the original read-only parameters. Both sets live with the port, so toggling
	// never discards a pipeline that has already been bound. No model data goes into the distributed cache.
	bool ReadyAcoProducts(ID3D12Device* device)
	{
		auto& p = port.products;
		if (p.acoReady)
			return true;
		static_assert(std::size(AcoProductLayers) == std::size(TunedProductsLayers));
		if (!p.acoQueued)
		{
			const auto fail = []()
				{
					port.acoUNetFailed = true;
					Plugin::acoUNetFailed = true;
					Log::Warn("ACO RDNA2: couldn't prepare U-Net templates, keeping standard kernels");
					return false;
				};
			std::vector<Job> jobs;
			for (size_t n = 0; n < std::size(AcoProductLayers); n++)
			{
				const auto& l = AcoProductLayers[n];
				const auto& base = TunedProductsLayers[n];
				const auto& weights = p.acoWeights[n];
				const size_t slices = l.cout / 16;
				if (l.layer != base.layer || l.cin != base.cin || l.cout != base.cout ||
					!slices || weights.empty() || weights.size() % slices)
					return fail();
				const size_t count = weights.size() / slices;
				auto& layer = p.acoLayers[n];
				layer.params = p.layers[n].params;
				if (port.newAco && l.layer == 11 && slices == 1)
				{
					auto rows = TunedProducts::Fill(AcoRows11, 0, weights);
					if (!rows.empty())
						p.acoRows = std::make_shared<const std::vector<uint32_t>>(std::move(rows));
				}
				for (uint32_t slice = 0; slice < slices; slice++)
				{
					auto code = TunedProducts::Fill(l.code, slice, std::span(weights).subspan(slice * count, count));
					if (code.empty())
						return fail();
					const auto& kept = layer.kernels.emplace_back(std::make_shared<const std::vector<uint32_t>>(std::move(code)));
					jobs.push_back({ generation, device, { reinterpret_cast<const uint8_t*>(kept->data()), kept->size() * 4 },
						false, { l.rootSignature.data(), l.rootSignature.size() }, kept, true });
				}
			}
			if (const auto& rows = p.acoRows)
			{
				const auto& root = AcoProductLayers[std::size(AcoProductLayers) - 1].rootSignature;
				jobs.push_back({ generation, device, { reinterpret_cast<const uint8_t*>(rows->data()), rows->size() * 4 },
					false, { root.data(), root.size() }, rows, true });
			}
			if (!Enqueue(std::move(jobs)))
				return fail();
			p.acoQueued = true;
			for (auto& weights : p.acoWeights)
				std::vector<TunedProducts::Weights>().swap(weights);
			return false;
		}
		for (const auto& layer : p.acoLayers)
			for (const auto& kernel : layer.kernels)
				if (!port.kernels.contains(reinterpret_cast<const uint8_t*>(kernel->data())))
					return false;
		p.acoReady = true;
		Log::Info("ACO RDNA2: seven U-Net layers specialized for the active weights");
		return true;
	}

	bool ReadyAcoDeep(ID3D12Device* device, int sizeClass)
	{
		// Port::kernels lives until the device changes. No allocations or
		// repeated lookups once this size has all five shaders.
		if (port.acoDeepReady[sizeClass])
			return true;
		std::array<Blob, std::size(AcoDeepLayers)> wanted{};
		for (size_t i = 0; i < wanted.size(); i++)
		{
			const auto& v = AcoDeepLayers[i].sizes[sizeClass];
			wanted[i] = { v.blob, v.size };
		}
		port.acoDeepReady[sizeClass] = Ready(device, wanted);
		return port.acoDeepReady[sizeClass];
	}

	// A generated frame further from its pair's middle than the middle one (4X: the 1st and 3rd of 3) or two
	// (5X: the 1st and 4th of 4). At 3X, where both are as far from the middle,
	// the 2nd of 2. None at 2X
	bool SideFrame(uint32_t slot, uint32_t slots)
	{
		if (slots == 2)
			return slot == 1;
		const uint32_t n = slots + 1, i = slot + 1; // the multiplier and the frame's position: time i / n
		const uint32_t distance = 2 * i > n ? 2 * i - n : n - 2 * i;
		return slots >= 3 && distance > n % 2;
	}

	// Whether this frame reuses the U-Net's deep output kept by the frames at its position. kernels: which ones made it
	bool ReuseDeep(const Recording& r, uint32_t W, uint32_t H, uint64_t kernels, uint32_t slots, uint32_t slot)
	{
		// Another multiplier: the positions' outputs kept are of an older run
		static uint32_t lastSlots = 0;
		if (std::exchange(lastSlots, slots) != slots)
			for (auto& d : deepReuse)
				d.Reset();
		ApplyReuseReset();
		return deepReuse[slot].Due(Mix(Mix(Mix(Mix(W, H), kernels), slots), TimeKey(r, false)));
	}

	// The captured U-Net on CUDA kernels (Path::Cuda): XeFG's input texture -> pm[UNetLayers], channels in order with
	// 0x80808080 added to every dword as XeFG's first layer reads them -> the twelve convs through pm[0 .. 11], an up
	// layer's input (pmUps) from the layer before it and its skip, which for the last one is the input's copy ->
	// XeFG's output texture
	Result RecordCudaUNet(Recording& r, ID3D12Device* device, const std::vector<Capture>& c, D3D12_GPU_DESCRIPTOR_HANDLE input,
		D3D12_GPU_DESCRIPTOR_HANDLE output, uint32_t W, uint32_t H, const uint32_t (&widths)[UNetLayers],
		const uint32_t (&heights)[UNetLayers], int sizeClass, uint32_t XW, uint32_t XH, bool side)
	{
		const bool scaled = W != XW || H != XH;
		const Blob inCopy = scaled ? B(PortCudaHalfIn) : B(PortCudaIn);
		const Blob outCopy = scaled ? B(PortCudaHalfOut) : B(PortCudaOut);
		// Two 16-bit texture dimensions fit in the unused fourth root constant.
		const uint32_t extent = scaled ? XW | (XH << 16) : 0;
		const CudaPick* picks[UNetLayers];
		std::vector<Blob> wanted = { B(PortRepackUNet), B(PortRepackUNetParams), inCopy, outCopy, C(CudaUp),
			C(CudaRepackW), C(CudaRepackP) };
		for (uint32_t i = 0; i < UNetLayers; i++)
		{
			picks[i] = &Pick(CudaLayer(uint32_t(CudaLayer::UNet0) + i), sizeClass);
			wanted.push_back(C(picks[i]->spec));
		}
		if (port.cudaFailed || !Ready(device, wanted))
			return Result::NotReady;

		auto& part = port.unet;
		auto& pm = side ? part.pmSide : part.pm;
		auto& pmUps = side ? part.pmSideUps : part.pmUps;
		Tensor& copy = pm[UNetLayers];
		bool tensors = EnsurePm(copy, W, H, 16);
		for (uint32_t i = 0; i < UNetLayers && tensors; i++)
		{
			const auto& d = UNetDefs[i];
			tensors = EnsurePm(pm[i], widths[i], heights[i], d.cout) &&
				(d.kind != UNetKind::Up || EnsurePm(pmUps[i], widths[i], heights[i], d.cin));
		}
		// Reused: each frame position its own, as in RecordUNet
		const uint32_t slots = (std::min)(r.slots, DeepSlots), slot = (std::min)(r.slot, slots - 1);
		Tensor& deep = slots > 1 ? part.pmDeep[slot] : pm[DeepLast];
		tensors = tensors && EnsurePm(deep, widths[DeepLast], heights[DeepLast], UNetDefs[DeepLast].cout);
		if (!tensors)
			return CudaOff("creating the CUDA kernels' tensors");
		const auto tensorAt = [&](uint32_t i) -> const Tensor& { return i == DeepLast ? deep : pm[i]; };

		auto list = r.list;
		if (!Repacked(part, r.path) && !RepackUNet(list, c, false))
			return Result::Failed;
		if (!CudaRepackDue(part))
			return Result::NotReady;
		if (!part.cudaRepacked)
		{
			CudaLayerShape layers[UNetLayers];
			for (uint32_t i = 0; i < UNetLayers; i++)
				layers[i] = { i, UNetDefs[i].cin, UNetDefs[i].cout, i != 0, true };
			if (!RepackCuda(list, part, layers))
				return CudaOff("repacking the weights for the CUDA kernels");
		}

		if (!part.logged)
		{
			part.logged = true;
			Log::Info("Network port ({}): fusion U-Net {}x{} on the port's kernels", PathName(r.path), W, H);
		}

		const bool reuse = ReuseDeep(r, W, H, 2, slots, slot); // RecordUNet has 0 and 1
		// On Vulkan these wait with the warp. Not asked for before all is ready: until then XeFG's own layers can wait with it
		D3D12OnVk::OpticalUNet(list);
		UavBarrier(list);

		// The texture and the texels around it that the first conv's positions reach
		Use(list, K(inCopy.data));
		const uint32_t ki[4] = { W, H, copy.padded, extent };
		setConstants(list, 0, 4, ki, 0);
		setTable(list, 1, input);
		setUav(list, 2, copy.buffer->GetGPUVirtualAddress());
		dispatch(list, (W + 3 + 7) / 8, (H + 4 + 7) / 8, 1);
		UavBarrier(list);

		for (uint32_t i = 0; i < UNetLayers; i++)
		{
			if (reuse && i >= DeepFirst && i <= DeepLast)
				continue;
			const auto& d = UNetDefs[i];
			const Tensor* in = i ? &tensorAt(i - 1) : &copy;
			const Tensor& out = tensorAt(i);
			if (d.kind == UNetKind::Up)
			{
				// The last one's skip is XeFG's input, as its copy holds it (mode 1)
				const Tensor& skip = d.skip < 0 ? copy : tensorAt(d.skip);
				const Tensor& up = pmUps[i];
				if (!Launch(list, CudaUp, PortCuda::Up(up.width, up.height, d.cin, d.skip < 0 ? 1 : 0, in->padded, skip.padded,
					up.padded, Address(*in), Address(skip), Address(up), CudaUp.warps)))
					return CudaOff("a launch");
				in = &up;
			}

			// The layers before an up layer keep their sign (XeFG's 56280, 35316, 28764), the others are clamped at 0
			const int32_t lo = i == 6 || i == 8 || i == 10 ? -128 : 0;
			const CudaPick& pick = *picks[i];
			if (!Launch(list, pick.spec, PortCuda::Conv(*pick.variant, widths[i], heights[i], in->padded, out.padded,
				Address(*in), Address(part.cudaWeights[i]), Address(part.cudaParams[i]), Address(out), pick.spec.warps,
				pick.pl, { 0, 0, 0, lo })))
				return CudaOff("a launch");
		}

		const Tensor& last = pm[UNetLayers - 1];
		Use(list, K(outCopy.data));
		const uint32_t ko[4] = { W, H, last.padded, extent };
		setConstants(list, 0, 4, ko, 0);
		setUav(list, 1, last.buffer->GetGPUVirtualAddress());
		setTable(list, 2, output);
		dispatch(list, (XW + 7) / 8, (XH + 7) / 8, 1);
		UavBarrier(list);
		return Result::Done;
	}

	// One of the U-Net's layers as PrepareDirect does the flow nets'. buffers: input, weights, params, output, skip (or
	// null)
	NativeState PrepareUNetLayer(std::shared_ptr<Aco22::Direct>& entry, uint32_t layer, const UINT (&constants)[12],
		Aco22::Grid grid, const Aco22::Buffers& buffers)
	{
		if (entry && entry->grid.image == grid.image && entry->Matches(constants, grid.spatial, buffers))
			return NativeState::Ready;
		if (!grid.image)
			return NativeState::Failed;
		if (!port.acoBudget)
			return NativeState::Later;
		port.acoBudget--;

		// The biases follow the scales
		Aco22::Args args{};
		args.format = port.acoTarget.Format();
		Aco22::UNetWords(args, constants, grid.spatial);
		if (!args.Add(1, buffers[0]) || !args.Add(2, buffers[1]) || !args.Add(3, buffers[2]) ||
			!args.Add(4, buffers[2], UNetDefs[layer].cout * 4) || !args.Add(5, buffers[3]) ||
			(buffers[4] && !args.Add(6, buffers[4])) ||
			((args.words[25] | args.words[29] | args.words[33]) & 0x4000u)) // PrepareDirect's check, of what scalar loads read
			return NativeState::Failed;

		auto next = std::make_shared<Aco22::Direct>();
		const HRESULT hr = MakeNative(*next, args, grid, layer);
		if (FAILED(hr))
		{
			Log::Warn("ACO direct {}: U-Net layer {} failed {:08X}, keeping DXIL", port.acoTarget.name, layer, unsigned(hr));
			return NativeState::Failed;
		}
		next->Retain(buffers);
		if (entry)
			DeferredDestroy::Add(std::move(entry));
		entry = std::move(next);
		return NativeState::Ready;
	}

	// The main or the side frames' native U-Net, whose commands may still be queued
	void RetireNativeUNet(bool side)
	{
		for (auto& set : port.acoUNet[side])
			for (auto& entry : set)
				if (entry)
					DeferredDestroy::Add(std::move(entry));
	}

	// The captured U-Net, the port's way: XeFG's input texture (R81, half resolution, 16 channels) -> its output
	// texture, the 11 textures between them (read by nothing else) stay unwritten. Failed: nothing recorded
	Result RecordUNet(Recording& r)
	{
		Profile::Part profilePart("unet");
		ComPtr<ID3D12Device> device;
		if (FAILED(r.list->GetDevice(IID_PPV_ARGS(&device))) || !PrepareNetwork(device.Get()))
			return Result::Failed;

		const auto& c = r.captured;
		const auto input = Descriptor(c[0], Srv, 0), output = Descriptor(c[11], Uav, 0);
		const std::vector<uint32_t>* k[UNetLayers];
		for (uint32_t i = 0; i < UNetLayers; i++)
			if (k[i] = Constants(c[i]); !k[i] || k[i]->size() < 2)
				return Result::Failed;
		if (!input.ptr || !output.ptr)
			return Result::Failed;

		uint32_t widths[UNetLayers], heights[UNetLayers];
		const uint32_t XW = (*k[0])[0], XH = (*k[0])[1];
		UNetSizes(XW, XH, widths, heights);
		if (!UNetSizesMatch(k, widths, heights))
			return Result::Failed;

		// valarck: the network at 3/4 or 1/2 of XeFG's input size (Plugin::Options::unetScale), on the dot product
		// kernels, SPIR-V (TunedUNetScale.h) or DXIL (TunedUNetScaleDxil.h, the D3D12 path): XeFG's
		// input texture resampled into the port's tensors, the last layer's output interpolated into XeFG's output
		// texture. Every layer at the smaller size, the size class of that size
		const bool dot = r.path == Path::DotProduct;
		// CUDA resamples in the existing texture copies. Wave matrices (RDNA 3 and 4) have a first layer of their own for it, and
		// layer 9's kernel for the last one: the same convolution, writing a tensor. Ignore a saved DP4a-only 3/4 setting.
		const bool cuda = r.path == Path::Cuda;
		const int32_t requested = std::clamp(Plugin::options.unetScale.load(), 0, 2);
		const PortUNetVariant first = UNetFirst(r.path);
		const int32_t menuScale = !dot && requested == 1 ? 0 : requested;
		const bool scalable = (dot || cuda || first.blob) && !port.scaleFailed;
		// "Side frames' U-Net at 1/2": at 4X and up the frames away from the pair's middle at 1/2, the
		// middle one(s) at the menu's resolution; at 3X the 2nd generated frame. Each kind keeps its own
		// tensors (Part::side*) and each frame position its own deep output, so no size changes from one frame to the next
		const bool sides = scalable && menuScale != 2 && Plugin::options.unetSideHalf && r.slots >= 2;
		const bool side = sides && SideFrame(r.slot, r.slots);
		const int32_t scale = side ? 2 : menuScale;
		// Even sizes, so that layer 0's pooling reads no further than the halo it's given
		const auto scaledSize = [](uint32_t n, int32_t s)
			{ return s ? (std::max)(2u, (n * (s == 1 ? 3 : 2) / 4 + 1) / 2 * 2) : n; };
		const uint32_t W = scalable ? scaledSize(XW, scale) : XW, H = scalable ? scaledSize(XH, scale) : XH;
		const bool scaled = W != XW || H != XH;
		static int32_t loggedScale = 0;
		static bool loggedSides = false;
		const bool scaleChanged = std::exchange(loggedScale, menuScale) != menuScale;
		if (std::exchange(loggedSides, sides) != sides || scaleChanged)
		{
			const uint32_t mainW = scalable ? scaledSize(XW, menuScale) : XW, mainH = scalable ? scaledSize(XH, menuScale) : XH;
			if (menuScale && !scalable)
				Log::Info("Network port: reduced U-Net resolution unavailable, "
					"it stays at {}x{}", XW, XH);
			else if (sides)
				Log::Info("Network port: fusion U-Net at {}x{} of XeFG's {}x{}, the side frames of a pair at {}x{}", mainW,
					mainH, XW, XH, scaledSize(XW, 2), scaledSize(XH, 2));
			else
				Log::Info("Network port: fusion U-Net at {}x{} of XeFG's {}x{}", mainW, mainH, XW, XH);
		}
		if (scaled)
			UNetSizes(W, H, widths, heights);

		const int sizeClass = UNetSizeClass(W, H);
		const auto* const variantSizes = UNetVariants(r.path, Early(r.path));
		// At 1/2 the last layer has the size that layer 9 has in the full network, so layer 9's tiles are those of the full size
		const auto variantOf = [&](uint32_t i) -> const PortUNetVariant&
			{
				return scaled && i == 0 ? first : scaled && i == UNetLayers - 1 ? variantSizes[UNetSizeClass(XW, XH)][9] :
					variantSizes[sizeClass][i];
			};
		const auto& dots = port.llpcDots ? PortUNetDotLlpcLayers
			: (port.dxilDots ? PortUNetDotDxilLayers : PortUNetDotLayers)[port.dotTable][sizeClass];
		const auto& scaledLayers = (port.dxilDots ? TunedUNetScaleDxilLayers : TunedUNetScaleLayers)[port.dotTable][sizeClass];
		// The exact same reduced input serves the first conv and the last skip. Pair producer
		// and consumer only for the measured fused variant. All other variants keep both tensors.
		const bool single = dot && scaled && !port.dxilDots && scaledLayers.last.blob == TunedUNetScale1 && scaledLayers.last.fused;
		// dxilDots: native D3D12, whichever the path
		const Blob down = port.dxilDots ? B(TunedUNetDownDxil) : single ? B(TunedDownSingle) : B(TunedUNetDown);
		const Blob upscale = port.dxilDots ? B(TunedUNetUpscaleDxil) : B(TunedUNetUpscale);
		// The SPIR-V paths, whose passes D3D12OnVk can hold a warp for
		const bool vulkan = r.path == Path::CooperativeMatrix || (dot && !port.dxilDots);
		// Seven layers with fewer products, at any size (RecordCoarse gets them ready)
		const bool fewer = dot && !port.dxilDots && FastUNet() && port.products.state == Products::Ready;
		// Snapshot once per U-Net. The workgroup grid and the selected bytecode must stay together.
		const bool dedicated = r.allowAco && dot && Plugin::options.fastNetworks && !port.acoUNetFailed && D3D12OnVk::Rdna2Aco(device.Get());
		const bool acoProducts = dedicated && fewer && ReadyAcoProducts(device.Get());
		const bool acoDeep = dedicated && !port.acoUNetFailed && ReadyAcoDeep(device.Get(), sizeClass);
		// Validate the regular kernels first. ACO has its own asynchronous readiness
		// checks, and may be selected only once a full recording is guaranteed.
		bool useDeep = false;
		const auto* productLayers = port.products.layers;
		// Layers 0 and 11 of a reduced network have buffers where these have XeFG's textures
		const auto productsOf = [&](uint32_t i) -> const Products::Layer*
			{
				for (size_t n = 0; fewer && !(scaled && (i == 0 || i == UNetLayers - 1)) && n < std::size(TunedProductsLayers); n++)
					if (TunedProductsLayers[n].layer == i)
						return &productLayers[n];
				return nullptr;
			};
		const auto code = [](const std::shared_ptr<const std::vector<uint32_t>>& kernel)
			{ return Blob{ reinterpret_cast<const uint8_t*>(kernel->data()), kernel->size() * 4 }; };
		// A full U-Net on small inputs can also use the row-loop variant of layer 11.
		const auto& rows = port.products.acoRows;
		const bool loopRows = acoProducts && !scaled && rows && W <= 1280 && H <= 720 &&
			port.kernels.contains(code(rows).data);
		// The fused up + last convolution variant has dynamic extents. Only the tile
		// changes, not W, H, the weights or the skip. Keep the user's scaled variants intact.
		const bool optical = vulkan && D3D12OnVk::OpticalUNet(r.list);
		const auto& last = PortUNetDotLayers[0][0][UNetLayers - 1];
		const bool fuseLast = !fewer && optical && dot && !port.dotTable && !port.llpcDots && XW == 1280 && XH == 720 && !scaled && last.fused &&
			Ready(device.Get(), { { last.blob, last.size } });
		// The layers with a faster kernel that writes the same bytes, once they're all compiled
		// The product kernels already supply all four tuned layers (0, 7, 9, 11).
		bool fast = !fewer && dot && !scaled && FastUNet();
		if (fast)
		{
			std::vector<Blob> blobs;
			for (const auto& l : FastLayers())
				blobs.push_back({ l.variant.blob, l.variant.size });
			fast = Ready(device.Get(), blobs);
		}
		const auto dotOf = [&](uint32_t i) -> const PortUNetDotVariant&
			{
				if (useDeep)
					for (const auto& l : AcoDeepLayers)
						if (l.layer == i)
							return l.sizes[sizeClass];
				if (fast)
					for (const auto& l : FastLayers())
						if (l.layer == i)
							return l.variant;
				if (fuseLast && i == UNetLayers - 1)
					return last;
				return scaled && i == 0 ? scaledLayers.first : scaled && i == UNetLayers - 1 ? scaledLayers.last : dots[i];
			};
		// A layer's kernel, and whether it computes the up layer's input itself
		const auto blobOf = [&](uint32_t i)
			{
				if (const auto* l = productsOf(i))
					return code(l->kernels[0]);
				if (single && i == UNetLayers - 1)
					return B(TunedLastSingle);
				return dot ? Blob{ dotOf(i).blob, dotOf(i).size } : Blob{ variantOf(i).blob, variantOf(i).size };
			};
		const auto fused = [&](uint32_t i)
			{ return productsOf(i) ? UNetDefs[i].kind == UNetKind::Up : dot ? dotOf(i).fused : variantOf(i).fused; };
		auto& part = port.unet;
		auto& t = side ? part.sideTensors : part.tensors;
		auto& ups = side ? part.sideUps : part.ups;
		auto& idle = side ? part.sideUpIdle : part.upIdle;
		auto& reduced = side ? part.sideReduced : part.reduced;

		if (r.path == Path::Cuda)
			return RecordCudaUNet(r, device.Get(), c, input, output, W, H, widths, heights, sizeClass, XW, XH, side);

		// The SPIR-V paths' up pass is PortUNetUp.comp
		if (port.quadUps < 0)
			port.quadUps = ForRdna4(device.Get(), "DLSSG_TO_XEFG_QUAD_UPS");
		const bool quads = port.quadUps != 0;
		// On a full ACO U-Net, layers 7, 9 and 11 fuse their upsample.
		// The only separate one is the buffer-to-buffer pass before layer 5.
		// Restrict it to a working int16 product path and preserve explicit QUAD.
		const bool packedUp = acoProducts && !scaled && !quads && !port.acoUpFailed &&
			Ready(device.Get(), { B(AcoUp) });
		const Blob upKernel = vulkan ? quads ? B(PortUNetUpQuadCoop) : B(PortUNetUpCoop)
			: quads ? B(PortUNetUpQuad) : B(PortUNetUp);
		const Blob upTexKernel = vulkan ? quads ? B(PortUNetUpTexQuadCoop) : B(PortUNetUpTexCoop)
			: quads ? B(PortUNetUpTexQuad) : B(PortUNetUpTex);
		const bool k32 = K32(r.path);
		std::array<Blob, 6 + UNetLayers> wanted{};
		size_t count = 0;
		wanted[count++] = k32 ? B(PortRepackUNetK32) : B(PortRepackUNet);
		wanted[count++] = B(PortRepackUNetParams);
		wanted[count++] = upKernel;
		if (!packedUp)
			wanted[count++] = upTexKernel;
		for (uint32_t i = 0; i < UNetLayers; i++)
			wanted[count++] = blobOf(i);
		if (scaled)
		{
			wanted[count++] = down;
			wanted[count++] = upscale;
		}
		if (!Ready(device.Get(), std::span<const Blob>(wanted.data(), count)))
			return Result::NotReady;

		for (uint32_t i = 0; i < UNetLayers; i++)
		{
			const auto& d = UNetDefs[i];
			if (d.kind == UNetKind::Up)
			{
				// Build 31: retire a separate upsample input only after sustained fusion.
				// The main and side resolutions have independent buffers and counters.
				if (!fused(i))
				{
					idle[i] = 0;
					if (!EnsureTensor(ups[i], widths[i], heights[i], d.cin, 4))
						return Result::Failed;
				}
				else if (ups[i].buffer && ++idle[i] > 2000)
				{
					port.retired.push_back(std::move(ups[i].buffer));
					ups[i] = {};
					idle[i] = 0;
				}
			}
			if (i < UNetLayers - 1 && !EnsureTensor(t[i], widths[i], heights[i], d.cout, 4))
				return Result::Failed;
		}
		// Leave any previous skip allocation alone, since earlier frames may still reference it.
		if (scaled && (!EnsureTensor(reduced[0], W, H, 16, 4) ||
			(!single && !EnsureTensor(reduced[1], W, H, 16, 4)) ||
			!EnsureTensor(reduced[2], W, H, 16, 4)))
			return Result::Failed;
		const auto& skipInput = reduced[single ? 0 : 1];

		auto list = r.list;
		if (!Repacked(part, r.path) && !RepackUNet(list, c, k32))
			return Result::Failed;

		if (!part.logged)
		{
			part.logged = true;
			Log::Info("Network port ({}): fusion U-Net {}x{} on the port's kernels",
				PathName(r.path), W, H);
		}

		UavBarrier(list);

		// With several generated frames per pair (3X and up) each frame position has its own deep output, reused by
		// the same position of later pairs: the same interpolation time (a pair's frames differ in their time, and
		// the deep layers' output depends on it: sharing it within a pair flickered)
		const uint32_t slots = (std::min)(r.slots, DeepSlots), slot = (std::min)(r.slot, slots - 1);
		Tensor& deep = slots > 1 ? part.deepSlots[slot] : t[DeepLast];
		if (slots > 1 && !EnsureTensor(deep, widths[DeepLast], heights[DeepLast], UNetDefs[DeepLast].cout, 4))
			return Result::Failed;
		const bool reuse = ReuseDeep(r, W, H, dot, slots, slot);
		const auto tensorAt = [&](uint32_t i) -> const Tensor* { return i == DeepLast ? &deep : &t[i]; };

		// One choice covers all twelve layers, addressing, tile sizes and upsampling.
		// Deep variants must have the same fusion layout as the allocated regular tensors.
		const bool compare = acoDeep && acoProducts &&
			std::ranges::all_of(AcoDeepLayers, [&](const auto& l) { return l.sizes[sizeClass].fused == dotOf(l.layer).fused; });
		auto& test = port.unetTest[side ? 1 : 0];
		unsigned route = 0;
		if (compare)
		{
			const uint64_t key = (uint64_t(XW) << 32) | (uint64_t(XH) << 8) | (r.slots << 4) |
				(packedUp ? 8u : 0u) | (quads ? 4u : 0u) | (scaled ? 2u : 0u) | 1u;
			route = test.Begin(port.device, list, W, H, r.slot, side ? "RADV side U-Net" : "RADV U-Net", "regular",
				loopRows ? "dedicated rows" : "dedicated", loopRows ? "dedicated 2D" : nullptr, key, reuse);
		}
		useDeep = route != 0;

		const auto constantsOf = [&](uint32_t i, const Tensor* in, const Tensor* out, const Tensor* skip, uint32_t unitsX,
			uint32_t unitsY) -> std::array<UINT, 12>
			{
				const uint32_t outW = widths[i], outH = heights[i], pooled = UNetDefs[i].kind == UNetKind::Pool ? 2 : 1;
				return { pooled * outW, pooled * outH, out ? out->padded : 0, unitsX, in ? in->rows : 0, in ? in->padded : 0,
					outW, outH, out ? out->rows : 0, unitsY, skip ? skip->padded : 0, skip ? skip->rows : 0 };
			};
		// Reduced: the first layer's input, the last up layer's skip and the last layer's output are the port's
		const auto inputOf = [&](uint32_t i) { return i > 0 ? tensorAt(i - 1) : scaled ? &reduced[0] : nullptr; };
		const auto skipOf = [&](uint32_t i) -> const Tensor*
			{
				return UNetDefs[i].kind != UNetKind::Up ? nullptr : UNetDefs[i].skip >= 0 ? tensorAt(UNetDefs[i].skip) :
					scaled ? &skipInput : nullptr;
			};
		const auto outputOf = [&](uint32_t i) { return i < UNetLayers - 1 ? tensorAt(i) : scaled ? &reduced[2] : nullptr; };

		// On D3D12: the layers on ACO's machine code (aco/UNet.h for RDNA 2, aco/Overclockers.h for RDNA 3 and 4), timed against the DXIL ones, which run until it
		// has measured faster. All that has an object, or only the deep layers, whose kernels were made for RDNA 2.
		// The layers that write or read the deep output have an object for each of its slots
		auto& directs = port.acoUNet[side];
		const auto directOf = [&](uint32_t i) -> std::shared_ptr<Aco22::Direct>&
			{ return directs[slots > 1 && (i == DeepLast || i == DeepLast + 1) ? slot + 1 : 0][i]; };
		const uint64_t nativeKey = 1u | (fast ? 2u : 0u) | (scaled ? 4u : 0u);
		const uint64_t workload = uint64_t(W) << 32 | uint64_t(H) << 8 | nativeKey;
		const bool matrices = AcoMatrices(r.path);
		// RDNA 3 and 4. Theirs read XeFG's input and write its output, so with a lower resolution the first layer and the last one, which
		// have tensors there, stay on the port's kernels
		const auto passOf = [&](uint32_t i)
			{
				const auto weights = MemoryOf(part.weights[i].Get()), params = MemoryOf(part.params[i].Get());
				if (i == UNetLayers - 1)
					return Overclockers::UNetTail(port.acoTarget, W, H, TensorOf(*inputOf(i)), weights, params);
				Overclockers::Tensor in, skip;
				if (inputOf(i))
					in = TensorOf(*inputOf(i));
				if (skipOf(i))
					skip = TensorOf(*skipOf(i));
				return Overclockers::UNetLayer(port.acoTarget, i, W, H, inputOf(i) ? &in : nullptr, skipOf(i) ? &skip : nullptr,
					TensorOf(*outputOf(i)), weights, params);
			};
		const auto passTables = [&](uint32_t i)
			{
				return i == UNetLayers - 1 ? Overclockers::Tables{ { input, {}, {}, output } } : i ? Overclockers::Tables{} :
					Overclockers::Tables{ { input } };
			};
		struct NativeLayer { bool there, fused; };
		const auto nativeLayer = [&](uint32_t i) -> NativeLayer
			{
				if (matrices) // those that can be compared: the last one writes XeFG's texture
					return { i < UNetLayers - 1 && (i > 0 || !scaled), true };
				const auto* v = Aco22::UNetVariant(i, sizeClass, scaled);
				return { v != nullptr, v && v->fused };
			};
		bool native = r.allowAco && port.newAco && port.acoUNetRejected[side] != workload &&
			(matrices || (dot && port.dxilDots && !port.dotTable && port.acoTarget.object && FastNetworks()));
		const bool settled = test.trial.Settled(W, H, nativeKey);
		if (!native || (settled && !test.trial.selected)) // measured slower: made again if it's measured again
			RetireNativeUNet(side);
		// target: a buffer that takes the layer's output instead of its own
		const auto prepareNative = [&](uint32_t i, std::shared_ptr<Aco22::Direct>& entry, ID3D12Resource* target)
			{
				const bool separate = UNetDefs[i].kind == UNetKind::Up && !nativeLayer(i).fused;
				const Tensor *in = separate ? &ups[i] : inputOf(i), *out = outputOf(i), *skip = separate ? nullptr : skipOf(i);
				auto state = NativeState::Failed;
				// The up pass only has its output where the DXIL kernels need it
				if (in && out && in->buffer && !(separate && fused(i)))
				{
					UINT words[12];
					Aco22::Grid grid;
					const auto* v = Aco22::UNetVariant(i, sizeClass, scaled);
					grid = Aco22::UNetGrid(*v, UNetDotGroups(*v, widths[i], heights[i]));
					std::ranges::copy(constantsOf(i, in, out, skip, 0, 0), words);
					const Aco22::Buffers buffers{ in->buffer.Get(), part.weights[i].Get(), part.params[i].Get(),
						target ? target : out->buffer.Get(), skip ? skip->buffer.Get() : nullptr };
					state = PrepareUNetLayer(entry, i, words, grid, buffers);
				}
				if (state == NativeState::Failed)
				{
					Log::Warn("ACO direct {}: U-Net layer {} of {}x{} can't run on it, the U-Net keeps DXIL", port.acoTarget.name, i, W, H);
					port.acoUNetRejected[side] = workload;
					RetireNativeUNet(side);
				}
				return state;
			};
		// Neither measured nor used until every layer has written the same bytes here
		const AcoNet checkNet = side ? AcoSideUNetNet : AcoUNetNet;
		auto& check = port.acoChecks.nets[checkNet];
		const bool checking = native && !check.Configure(workload, UNetLayers);
		for (uint32_t i = check.Step(); checking && i < UNetLayers && !nativeLayer(i).there; i++)
		{
			check.Skip();
			LogAcoPassed(checkNet);
		}
		native = native && !checking && (!settled || test.trial.selected);
		if (native && matrices)
		{
			std::vector<Overclockers::Pass> passes;
			for (uint32_t i = scaled ? 1 : 0; i < (scaled ? UNetLayers - 1 : UNetLayers); i++)
				passes.push_back(passOf(i));
			const auto state = PreparePasses(passes);
			native = state == NativeState::Ready;
			if (state == NativeState::Failed)
			{
				Log::Warn("ACO {}: the U-Net of {}x{} keeps DXIL", port.acoTarget.name, W, H);
				port.acoUNetRejected[side] = workload;
			}
		}
		for (uint32_t i = 0; i < UNetLayers && native && !matrices; i++)
			if (nativeLayer(i).there)
				native = prepareNative(i, directOf(i), nullptr) == NativeState::Ready;
		const uint32_t nativeRoute = native ? test.Begin(port.device, list, W, H, r.slot, side ? "side U-Net" : "U-Net", "DXIL", "ACO",
			matrices ? nullptr : "ACO deep layers", nativeKey, reuse) : 0;
		const auto onPass = [&](uint32_t i) { return matrices && nativeRoute && (nativeLayer(i).there || (i == UNetLayers - 1 && !scaled)); };
		const auto nativeOf = [&](uint32_t i) -> const Aco22::Direct*
			{ return matrices ? nullptr : nativeRoute == 1 || (nativeRoute == 2 && i >= 3 && i <= 8) ? directOf(i).get() : nullptr; };
		if (useDeep)
			productLayers = port.products.acoLayers;
		const auto* productDefs = useDeep ? AcoProductLayers : TunedProductsLayers;
		const Blob chosenUp = useDeep && packedUp ? B(AcoUp) : upKernel;

		// valarck: XeFG's input -> layer 0's input (as layer 0 reads the texture) and the last up layer's skip (as it
		// reads it), both at the reduced size (TunedUNetDown.comp)
		if (scaled)
		{
			const Tensor& in = reduced[0];
			Use(list, K(down.data));
			const uint32_t kd[12] = { XW, XH, W, H, in.padded, in.rows };
			setConstants(list, 0, 12, kd, 0);
			setUav(list, 1, in.buffer->GetGPUVirtualAddress());
			setUav(list, 2, skipInput.buffer->GetGPUVirtualAddress());
			setUav(list, 3, in.buffer->GetGPUVirtualAddress()); // not read
			setTable(list, 4, input);
			dispatch(list, (in.padded + 7) / 8, (in.rows + 7) / 8, 1); // 8 x 8 pixels per group
			UavBarrier(list);
		}

		// out: where layer i's output goes, null: XeFG's texture
		const auto record = [&](uint32_t i, const Aco22::Direct* direct, const Tensor* out)
		{
			const auto& d = UNetDefs[i];
			const auto& v = variantOf(i);
			const Tensor* in = inputOf(i);
			const Tensor* skip = skipOf(i);

			if (d.kind == UNetKind::Up && !(direct ? nativeLayer(i).fused : fused(i)))
			{
				// skip + upsampled previous output -> the conv's input
				const Tensor& up = ups[i];
				Use(list, K((skip ? chosenUp : upTexKernel).data));
				const uint32_t ku[12] = { up.width, up.height, up.padded, up.rows, in->padded, in->rows,
					skip ? skip->padded : 0, skip ? skip->rows : 0, 0, 0, 0, 0 };
				setConstants(list, 0, 12, ku, 0);
				setUav(list, 1, in->buffer->GetGPUVirtualAddress());
				setUav(list, 2, (skip ? skip : in)->buffer->GetGPUVirtualAddress());
				setUav(list, 3, up.buffer->GetGPUVirtualAddress());
				if (!skip)
					setTable(list, 4, input);
				// A thread per pixel, or per low-res one
				const uint32_t threads = quads ? (up.width + 1) / 2 * ((up.height + 1) / 2) : up.width * up.height;
				dispatch(list, (threads + 63) / 64, d.cin / 16, 1);
				UavBarrier(list);
				in = &up;
			}

			if (direct)
			{
				RunNative(list, *direct, out->buffer.Get()); // a layer that writes XeFG's texture has none
				return;
			}

			// Conv positions in units of MT x 16 pixels of a row, or (pooling, fused up) 16 pixels x MT rows; the dot
			// product kernels have no units
			const bool pool = d.kind == UNetKind::Pool, vertical = pool || fused(i);
			const uint32_t outW = widths[i], outH = heights[i];
			const uint32_t convW = pool ? 2 * outW : outW, convH = pool ? 2 * outH : outH;
			const uint32_t tilesX = (convW + 15) / 16;
			const uint32_t unitsX = dot ? 0 : vertical ? tilesX : (tilesX + v.MT - 1) / v.MT;
			const uint32_t unitsY = dot ? 0 : pool ? outH : vertical ? (convH + v.MT - 1) / v.MT : convH;
			const auto kc = constantsOf(i, in, out, skip, unitsX, unitsY);
			const auto* products = productsOf(i);
			const auto params = products ? port.products.params->GetGPUVirtualAddress() + products->params :
				part.params[i]->GetGPUVirtualAddress();
			const auto run = [&](const uint8_t* blob, UINT x, UINT y)
				{
					Use(list, K(blob));
					setConstants(list, 0, 12, kc.data(), 0);
					setUav(list, 1, (in ? in->buffer : port.magic)->GetGPUVirtualAddress());
					setSrv(list, 2, part.weights[i]->GetGPUVirtualAddress());
					setSrv(list, 3, params);
					setSrv(list, 4, params + d.cout * (products ? 8 : 4));
					setUav(list, 5, (out ? out->buffer : port.magic)->GetGPUVirtualAddress());
					UINT slot = 6;
					if ((i == 0 && !scaled) || (fused(i) && !skip))
						setTable(list, slot++, input);
					else if (fused(i))
						setUav(list, slot++, skip->buffer->GetGPUVirtualAddress());
					if (!out)
						setTable(list, slot++, output);
					if (r.path == Path::AmdIntrinsics)
						setUav(list, slot++, port.magic->GetGPUVirtualAddress());
					dispatch(list, x, y, 1);
				};
			if (products)
			{
				// A kernel for every 16 output channels, one next to another
				const auto& l = productDefs[products - productLayers];
				const uint32_t x = (outW + l.wide - 1) / l.wide, y = (outH + l.tall - 1) / l.tall;
				const bool flat = !useDeep && d.kind == UNetKind::Up;
				if (loopRows && route == 1 && i == 11)
					run(code(rows).data, x, y);
				else
					for (const auto& kernel : products->kernels)
						run(code(kernel).data, flat ? x * y : x, flat ? 1 : y);
			}
			else if (dot)
				run(blobOf(i).data, UNetDotGroups(dotOf(i), outW, outH), d.cout / (dotOf(i).OC * dotOf(i).OSPLIT));
			else
				run(blobOf(i).data, (unitsX * unitsY + v.WAVES - 1) / v.WAVES, d.cout / 16 / v.NT);
			UavBarrier(list);
		};

		// One buffer for all the layers' second outputs
		const auto secondOutput = [&]
			{
				uint64_t most = 0;
				for (uint32_t l = 0; l < UNetLayers; l++)
					if (const auto* o = outputOf(l))
						most = (std::max)(most, TensorBytes(*o));
				return AcoCheckTarget(most);
			};
		for (uint32_t i = 0; i < UNetLayers; i++)
		{
			if (reuse && i >= DeepFirst && i <= DeepLast)
				continue;
			const Tensor* out = outputOf(i);
			if (i == UNetLayers - 1 && onPass(i) && test.trial.Settled(W, H, nativeKey) && test.trial.selected &&
				DeferTail(r, W, H, TensorOf(*inputOf(i)), MemoryOf(part.weights[i].Get()), MemoryOf(part.params[i].Get()), passOf(i), passTables(i)))
				continue;
			if (onPass(i))
				RunPass(list, passOf(i), passTables(i));
			else
				record(i, nativeOf(i), out);

			if (checking && matrices && nativeLayer(i).there)
			{
				uint64_t most = 0;
				for (uint32_t l = 0; l < UNetLayers - 1; l++)
					most = (std::max)(most, TensorBytes(*outputOf(l)));
				CheckPass(list, checkNet, i, *out, most, passOf(i), passTables(i));
			}
			else if (checking && out && nativeLayer(i).there && port.acoUNetRejected[side] != workload && check.Due(i) &&
				AcoCheckReady())
				if (auto* target = secondOutput(); target && prepareNative(i, port.acoChecks.direct, target) == NativeState::Ready)
					RecordAcoCheck(list, checkNet, i, "ACO", *out);
		}

		// valarck: the last layer's output -> XeFG's output texture at its size (TunedUNetUpscale.comp). Its root
		// signature is the last layer's with the texture, the parameters it doesn't read get what that layer's do
		if (scaled)
		{
			const Tensor& out = reduced[2];
			const auto params = part.params[UNetLayers - 1]->GetGPUVirtualAddress();
			Use(list, K(upscale.data));
			const uint32_t ku[12] = { XW, XH, W, H, out.padded, out.rows };
			setConstants(list, 0, 12, ku, 0);
			setUav(list, 1, out.buffer->GetGPUVirtualAddress());
			setSrv(list, 2, part.weights[UNetLayers - 1]->GetGPUVirtualAddress());
			setSrv(list, 3, params);
			setSrv(list, 4, params + UNetDefs[UNetLayers - 1].cout * 4);
			setUav(list, 5, port.magic->GetGPUVirtualAddress());
			setTable(list, 6, output);
			dispatch(list, (XW + 7) / 8, (XH + 7) / 8, 1);
			UavBarrier(list);
		}
		if ((compare || native) && !reuse)
			test.timer.End(list);
		// Now and then a layer that has just been shown from ACO once more on the regular kernels, as in WatchFlow
		if (nativeRoute && !reuse && AcoWatchDue(check))
			if (const uint32_t i = check.WatchLayer(UNetLayers, [&](uint32_t l) { return nativeOf(l) != nullptr || (onPass(l) && nativeLayer(l).there); }); i < UNetLayers)
			{
				const Tensor& shown = *outputOf(i);
				Tensor again = shown;
				again.buffer = secondOutput();
				const auto shape = ShapeOf(shown);
				const auto window = check.WatchPiece(shape);
				if (again.buffer && FillAcoPiece(shape, window, true))
				{
					record(i, nullptr, &again);
					CopyAcoPiece(list, again.buffer.Get(), window, false);
					CopyAcoPiece(list, shown.buffer.Get(), window, true);
					SendAcoPiece(list, checkNet, i, "ACO", shape, window, true);
				}
			}
		if (port.dxilDots && !reuse && !side)
			Plugin::acoUNet = native && test.trial.selected ? 3u : 0u;
		if (dedicated && !reuse && !side)
			Plugin::acoUNet = (compare && test.trial.selected ? 3u : 0u) | (scaled ? 4u : 0u);
		return Result::Done;
	}

	// This frame's U-Net at 1/2 on XeFG's own shaders: the menu's, or the side frames'
	bool StockHalf(const Recording& r)
	{
		const auto& o = Plugin::options;
		return o.unetScale == 2 || (o.unetSideHalf && r.slots >= 2 && SideFrame(r.slot, r.slots));
	}

	// RecordStockUNet's kernels are all created, as Ready: XeFG's layers once more, under the root signature of the passes around them
	bool StockUNetReady(ID3D12Device* device)
	{
		if (stockLayers.size() != UNetLayers - 1) // its 9 is the last one too
			return false;

		const Blob rootSignature = B(TunedUNetStockDownDxil);
		std::vector<Job> missing;
		for (const auto& [layer, blob] : stockLayers)
			if (!port.kernels.contains(blob->data()))
				missing.push_back({ generation, device, { blob->data(), blob->size() }, port.wave32, rootSignature, blob });
		for (const Blob& blob : { rootSignature, B(TunedUNetStockEdgeDxil), B(TunedUNetStockUpscaleDxil) })
			if (!port.kernels.contains(blob.data))
				missing.push_back({ generation, device, blob, port.wave32 });

		if (missing.empty())
			return true;
		port.failed |= !Enqueue(std::move(missing));
		return false;
	}

	// The captured U-Net at half its resolution on XeFG's own shaders, which take any size: they read texels by position, find 0
	// outside the texture and only write whole groups. Pooling halves the way this does, so every layer but the two smallest has
	// the size of one of XeFG's textures of a later layer, and it runs there: nothing of the dll's is needed. XeFG leaves these
	// textures readable for the whole network and orders its passes by UAV barriers alone, as this does. Failed: nothing recorded
	Result RecordStockUNet(Recording& r)
	{
		Profile::Part profilePart("unet");
		// XeFG's texture (the one its layer n writes) that each layer's output goes to. One is free again after its last reader:
		// the first's input stays until the end, the first three's are skips. Layer 6's stays for ReuseDeep: 2 to 6 write 3 to 5 only
		constexpr uint32_t InputAt = 0, At[UNetLayers] = { 1, 2, 4, 3, 5, 3, 4, 6, 5, 7, 8, 9 };
		// Pixels of its output that a group of each of XeFG's shaders writes
		constexpr uint32_t Groups[UNetLayers][2] = { { 16, 16 }, { 4, 16 }, { 4, 8 }, { 8, 4 }, { 16, 16 }, { 8, 16 }, { 16, 8 }, { 32, 8 },
			{ 8, 8 }, { 16, 32 }, { 8, 8 }, { 16, 32 } };
		const auto groups = [](uint32_t size, uint32_t of) { return (size + of - 1) / of; };

		const auto& c = r.captured;
		const std::vector<uint32_t>* k[UNetLayers];
		D3D12_GPU_DESCRIPTOR_HANDLE read[UNetLayers], write[UNetLayers], weights[UNetLayers]; // read: the texture each layer writes
		for (uint32_t i = 0; i < UNetLayers; i++)
		{
			if (k[i] = Constants(c[i]); !k[i] || k[i]->size() < 2 || k[i]->size() > 12)
				return Result::Failed;
			read[i] = i + 1 < UNetLayers ? Descriptor(c[i + 1], Srv, 0) : D3D12_GPU_DESCRIPTOR_HANDLE{ 1 };
			write[i] = Descriptor(c[i], Uav, 0);
			weights[i] = Descriptor(c[i], Srv, 1);
			// In one table, one after another
			if (!read[i].ptr || !write[i].ptr || !weights[i].ptr || Descriptor(c[i], Srv, 2).ptr != weights[i].ptr + port.increment ||
				Descriptor(c[i], Srv, 3).ptr != weights[i].ptr + 2 * uint64_t(port.increment))
				return Result::Failed;
		}
		const auto input = Descriptor(c[0], Srv, 0);
		if (!input.ptr)
			return Result::Failed;

		// XeFG's sizes and these
		const uint32_t XW = (*k[0])[0], XH = (*k[0])[1];
		uint32_t fullW[UNetLayers], fullH[UNetLayers], widths[UNetLayers], heights[UNetLayers];
		UNetSizes(XW, XH, fullW, fullH);
		if (!UNetSizesMatch(k, fullW, fullH))
			return Result::Failed;
		for (uint32_t i = 0; i < UNetLayers; i++)
			if (c[i].groups[0] != groups(fullW[i], Groups[i][0]) || c[i].groups[1] != groups(fullH[i], Groups[i][1]) || c[i].groups[2] != 1)
				return Result::Failed;
		const uint32_t W = fullW[InputAt], H = fullH[InputAt];
		UNetSizes(W, H, widths, heights);

		static uint64_t logged = 0;
		if (const uint64_t size = uint64_t(XW) << 32 | XH; std::exchange(logged, size) != size)
			Log::Info("Network port: fusion U-Net at {}x{} of XeFG's {}x{} on XeFG's own shaders", W, H, XW, XH);

		auto list = r.list;
		constexpr uint64_t StockAtHalf = 4; // StockReused has 3
		// XeFG has one texture for every generated frame of a pair
		const bool reuse = r.slots == 1 && ReuseDeep(r, W, H, StockAtHalf, 1, 0);
		const auto pass = [&](const uint8_t* blob, D3D12_GPU_DESCRIPTOR_HANDLE from, D3D12_GPU_DESCRIPTOR_HANDLE skip, uint32_t to,
			D3D12_GPU_DESCRIPTOR_HANDLE weight, const uint32_t (&constants)[12], uint32_t x, uint32_t y)
			{
				Use(list, K(blob));
				setConstants(list, 0, 12, constants, 0);
				setTable(list, 1, from);
				setTable(list, 2, skip);
				setTable(list, 3, write[to]);
				setTable(list, 4, weight);
				dispatch(list, x, y, 1);
				UavBarrier(list);
			};

		UavBarrier(list);
		pass(TunedUNetStockDownDxil, input, input, InputAt, weights[0], { XW, XH, W, H }, groups(W, 8), groups(H, 8));
		for (uint32_t i = 0; i < UNetLayers; i++)
		{
			if (reuse && i >= DeepFirst && i <= DeepLast)
				continue;
			const auto& d = UNetDefs[i];
			const auto from = read[i ? At[i - 1] : InputAt], skip = d.kind != UNetKind::Up ? from : read[d.skip < 0 ? InputAt : At[d.skip]];
			uint32_t constants[12]{};
			std::ranges::copy(*k[i], constants);
			const bool pool = d.kind == UNetKind::Pool;
			constants[0] = !pool ? widths[i] : i ? widths[i - 1] : W;
			constants[1] = !pool ? heights[i] : i ? heights[i - 1] : H;
			pass(stockLayers.at(c[i].shader->layer)->data(), from, skip, At[i], weights[i], constants, groups(widths[i], Groups[i][0]),
				groups(heights[i], Groups[i][1]));
			// In a larger texture: the next layer reads past the edge, where the last group and what ran before wrote
			if (widths[i] != fullW[At[i]] || heights[i] != fullH[At[i]])
				pass(TunedUNetStockEdgeDxil, from, from, At[i], weights[i], { 0, 0, widths[i], heights[i] },
					groups(2 * (widths[i] + heights[i] + 2), 64), d.cout / 16);
		}
		pass(TunedUNetStockUpscaleDxil, read[At[UNetLayers - 1]], input, UNetLayers - 1, weights[0], { XW, XH, W, H }, groups(XW, 8),
			groups(XH, 8));
		return Result::Done;
	}

	void Apply(ID3D12GraphicsCommandList* list, ID3D12RootSignature* rootSignature, ID3D12PipelineState* pso,
		const std::map<UINT, Arg>& args)
	{
		// Build 30: Intel's igd12umt64 expects a CM pipeline to be bound
		// when its root signature is restored after one of our passes.
		if (pso)
			setPipelineState(list, pso);
		if (rootSignature)
			setRootSignature(list, rootSignature);
		for (const auto& [i, a] : args)
		{
			switch (a.type)
			{
			case D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE: setTable(list, i, { a.value }); break;
			case D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS:
				setConstants(list, i, UINT(a.constants.size()), a.constants.data(), 0);
				break;
			case D3D12_ROOT_PARAMETER_TYPE_CBV: setCbv(list, i, a.value); break;
			case D3D12_ROOT_PARAMETER_TYPE_SRV: setSrv(list, i, a.value); break;
			case D3D12_ROOT_PARAMETER_TYPE_UAV: setUav(list, i, a.value); break;
			}
		}
	}

	// XeFG's own dispatches as captured, when the port can't take them
	void Replay(Recording& r)
	{
		for (const auto& c : r.captured)
		{
			Apply(r.list, c.rootSignature, c.pso, c.args);
			if (Profile::open)
				xefgLabel = Profile::XeFGLabel(c.pso, c.shader) + " (XeFG's, replayed)";
			dispatch(r.list, c.groups[0], c.groups[1], c.groups[2]);
			UavBarrier(r.list);
		}
	}

	// The captured dispatches are a whole part: first, down, 6 convs, head (the head is the last one captured)
	bool IsPart(const std::vector<Capture>& c, Layer first)
	{
		if (c.size() != Layers || c[0].shader->layer != first || c[1].shader->layer != Layer(int(first) + 1))
			return false;
		for (uint32_t i = 2; i < 8; i++)
			if (c[i].shader->layer != Layer(int(first) + 2))
				return false;
		return true;
	}

	// The captured dispatches are the whole U-Net (the last one is its second 35852)
	bool IsUNet(const std::vector<Capture>& c)
	{
		if (c.size() != UNetLayers)
			return false;
		for (uint32_t i = 0; i < UNetLayers; i++)
			if (c[i].shader->layer != (i < 11 ? Layer(int(Layer::UNet0) + i) : Layer::UNet9))
				return false;
		return true;
	}

	// What XeFG recorded of a part that didn't match and every pipeline it created: no entry of the part's first shader's
	// size means the pipelines never reached OnPipeline or are other blobs
	void LogSeen(uint32_t part, const std::vector<Capture>& c)
	{
		// The sizes of the part's first layer, in every set
		std::set<size_t> firsts;
		const Layer first = Layer(part == 0 ? int(Layer::CoarseIn) : part == 1 ? int(Layer::RefineIn) : int(Layer::UNet0));
		for (const auto& k : KnownShaders)
			if (k.layer == first)
				firsts.insert(k.size);

		std::string layers;
		for (const auto& cap : c)
			layers += std::format("{}{}", layers.empty() ? "" : ", ", LayerNames[int(cap.shader->layer)]);

		std::vector<Seen> list;
		{
			std::scoped_lock guard(lock);
			list = seen;
		}

		const auto sameSize = std::ranges::count_if(list, [&](const Seen& s) { return firsts.contains(s.size); });
		Log::Info("Network port: {} captured [{}], XeFG created {} distinct compute pipelines, {} of the first shader's sizes "
			"(size:hash, ? unknown)", PartNames[part], layers, list.size(), sameSize);

		std::string line;
		uint32_t n = 0;
		for (const auto& s : list)
		{
			line += std::format("{}{}:{:016x}{}", line.empty() ? "" : " ", s.size, s.hash, s.known ? "" : "?");
			if (++n % 6 == 0 || n == list.size())
			{
				Log::Info("Network port: pipelines {}", line);
				line.clear();
			}
		}
	}

	// A part that didn't match: its captured dispatches run as XeFG recorded them, from now on its shaders are left alone
	void Fail(Recording& r, uint32_t part)
	{
		Log::Error("Network port: XeFG's {} wasn't as expected ({} dispatches), XeFG's shaders run from now on",
			PartNames[part], r.captured.size());
		LogSeen(part, r.captured);
		partOff[part] = true;
		Replay(r);
		r.captured.clear();
		// XeFG's state as it left it
		Apply(r.list, r.rootSignature, r.pso, r.args);
	}

	// Set when the flow upsample runs XeFG's own shader, which can't scale
	std::atomic<bool> flowUnscaled = false;
	// A pipeline of the dll's stem couldn't be created: XeFG's stems run from then on
	std::atomic<bool> stemOff = false;

	// With both flow nets at 0.5 their outputs don't depend on the generated frame: the coarse flow at 1/4 and the
	// refinement's residual at 1/16 are the same for every frame of a pair, and nothing but the nets writes XeFG's two
	// buffers that hold them. So only a pair's first evaluation runs the nets (with what feeds them: the coarse flow's
	// upsamples and the feature warp), the others leave everything from the coarse net's first dispatch up to the flow
	// upsample out and only scale the flows again. This is the pair whose flows the buffers hold
	struct PairFlows
	{
		const void* key = nullptr;
		uint32_t dispatches = 0; // of the flow nets in the first evaluation
	};
	PairFlows pairFlows;
	// XeFG didn't record the flow nets the same way in a later evaluation: every evaluation runs them from then on
	std::atomic<bool> shareOff = false;

	// XeFG recorded something else than the first evaluation's flow nets: the dispatches left out run after all, as
	// XeFG set them up (with the frame's own time, so its flows aren't scaled either)
	void Unshare(Recording& r)
	{
		Log::Error("Network port: XeFG recorded {} dispatches where the pair's first evaluation had {} for its flow nets, "
			"every generated frame runs them from now on", r.skipped.size(), r.span);
		shareOff = true;
		for (const auto& c : r.skipped)
		{
			Apply(r.list, c.rootSignature, c.pso, c.args);
			if (Profile::open)
				xefgLabel = Profile::XeFGLabel(c.pso, c.shader) + " (XeFG's, unshared)";
			dispatch(r.list, c.groups[0], c.groups[1], c.groups[2]);
			UavBarrier(r.list);
		}
		r.skipped.clear();
		r.reuse = r.between = false;
		r.time = 0.0f;
		// XeFG's state as it left it
		Apply(r.list, r.rootSignature, r.pso, r.args);
	}

	// Shaders can take 16-bit floats on the device
	bool HalfFloats(ID3D12Device* device)
	{
		if (D3D12OnVk::IsDevice(device))
			return D3D12OnVk::HalfFloats(device);

		D3D12_FEATURE_DATA_D3D12_OPTIONS4 options{};
		return SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &options, sizeof(options))) &&
			options.Native16BitShaderOpsSupported;
	}

#include "MichauVulkan.inl"

	// XeFG's blend as the dll's sharp one (shaders/SharpBlend.hlsl), which warps with the motion vectors again. Failed:
	// XeFG's has to run
	Result RecordBlend(Recording& r, const Capture& blend)
	{
		ComPtr<ID3D12Device> device;
		if (!r.stem.shader || FAILED(r.list->GetDevice(IID_PPV_ARGS(&device))) || !Prepare(device.Get()) || port.sharpFailed)
			return Result::Failed;

		const auto* s = Constants(r.stem, 6);
		const auto* b = Constants(blend);
		// The blend's word 15 is XeFG's debug lines
		if (!s || !b || s->size() < 51 || b->size() < 16 || (*b)[15] != 0)
			return Result::Failed;

		const Blob kernel = HalfFloats(device.Get()) ? B(SharpBlendHalf) : B(SharpBlend);
		if (!Ready(device.Get(), { kernel }))
			return Result::NotReady;

		// Only the blend for 10-bit outputs reads its fourth warp from a texture, the other takes it from alphas
		const auto fourth = blend.shader->separate ? Descriptor(blend, Srv, 4) : D3D12_GPU_DESCRIPTOR_HANDLE{};
		if (blend.shader->separate && !fourth.ptr)
			return Result::Failed;

		// The stem's inputs, then the blend's, in the order of the shader's registers
		const D3D12_GPU_DESCRIPTOR_HANDLE inputs[] = {
			Descriptor(r.stem, Srv, 2), Descriptor(r.stem, Srv, 3), Descriptor(r.stem, Srv, 4), Descriptor(r.stem, Srv, 6),
			Descriptor(r.stem, Srv, 8), Descriptor(blend, Srv, 0), Descriptor(blend, Srv, 1), Descriptor(blend, Srv, 2),
			Descriptor(blend, Srv, 3), Descriptor(blend, Srv, 5), Descriptor(blend, Srv, 6), Descriptor(blend, Srv, 7),
			Descriptor(blend, Srv, 8), Descriptor(blend, Srv, 9), Descriptor(blend, Srv, 10),
			fourth.ptr ? fourth : Descriptor(blend, Srv, 3) };
		const auto output = Descriptor(blend, Uav, 0);
		if (!output.ptr || std::ranges::any_of(inputs, [](const auto& d) { return !d.ptr; }))
			return Result::Failed;

		const float t = std::bit_cast<float>((*s)[50]);
		if (!(t > 0.0f && t < 1.0f))
			return Result::Failed;

		const uint32_t constants[] = {
			(*b)[12], (*b)[13], (*b)[8], (*b)[9],   // the output's size and base
			(*s)[0], (*s)[1], (*s)[4], (*s)[5],     // the two real frames' bases
			(*s)[2], (*s)[3], (*s)[6], (*s)[7],     // and sizes
			(*s)[42], (*s)[43], (*s)[44], (*s)[45], // 1 / their textures' sizes
			(*s)[12], (*s)[13], (*s)[32], (*s)[33], // the motion vectors' size and base
			(*s)[16], (*s)[17], (*s)[20], (*s)[21], // the splat's size, the vectors' scale to it
			(*s)[26], (*s)[27], (*s)[22], (*s)[23], // a cell in output pixels, their offset
			std::bit_cast<uint32_t>(t / (1.0f - t)), r.stem.shader->layer == Layer::Stem ? 1u : 0u,
			(*b)[0], (*b)[1], (*b)[2], (*b)[3],     // the back buffer's and the UI's base
			(*b)[4], (*b)[5], (*b)[14],             // the HUD-less color's, the UI mode
			blend.shader->separate ? 1u : 0u };

		static bool logged = false;
		if (!std::exchange(logged, true))
			Log::Info("Sharp blend: {}x{}, motion vectors {}x{}, {} bit floats", constants[0], constants[1], constants[16],
				constants[17], kernel.data == SharpBlendHalf ? 16 : 32);

		Use(r.list, K(kernel.data));
		setConstants(r.list, 0, UINT(std::size(constants)), constants, 0);
		for (UINT i = 0; i < std::size(inputs); i++)
			setTable(r.list, 1 + i, inputs[i]);
		setTable(r.list, 1 + UINT(std::size(inputs)), output);
		// 8x8 threads of 2x2 pixels
		dispatch(r.list, (constants[0] + 15) / 16, (constants[1] + 15) / 16, 1);
		return Result::Done;
	}

#include "TunedNative.inl"

	// True for a dispatch of the flow nets that is left out. In the evaluation that runs them it only counts them
	bool Shared(Recording& r, UINT x, UINT y, UINT z)
	{
		if (!r.pair)
			return false;

		const bool first = r.shader && r.shader->layer == Layer::CoarseIn;
		const bool up = r.shader && r.shader->layer == Layer::FlowUp;

		if (!r.reuse)
		{
			if (r.between && up)
				r.between = false;
			else if (r.between)
				r.span++;
			else if (first && r.span == 0)
				r.between = true, r.span = 1;
			return false;
		}

		if (r.between)
		{
			if (up)
			{
				r.between = false;
				if (r.skipped.size() != r.span)
					Unshare(r);
				r.skipped.clear();
				return false;
			}

			r.skipped.push_back({ r.shader, r.rootSignature, r.pso, r.args, { x, y, z } });
			if (r.skipped.size() > r.span)
				Unshare(r);
			return true;
		}

		if (!first || r.left)
			return false;

		r.between = r.left = true;
		r.skipped.push_back({ r.shader, r.rootSignature, r.pso, r.args, { x, y, z } });
		return true;
	}

	// With XeFG's own networks, whichever of its two sets of flow net shaders: true for a dispatch of a reused part, which is
	// left out. Each layer writes a buffer or texture of its own that nothing else writes, so what it wrote the last time is
	// still there for the layers that read it, as the port's tensors are. XeFG's barriers stay. The U-Net's deep layers only at
	// 2X: from 3X up every generated frame of a pair would need its own output, and XeFG has one
	bool StockReused(Recording& r)
	{
		if (!r.stock || !r.shader)
			return false;

		const Layer layer = r.shader->layer;
		const bool unet = layer == Layer::UNet0;
		if (layer == Layer::CoarseIn || layer == Layer::RefineIn || (unet && r.slots == 1))
		{
			const auto* k = Constants({ r.shader, r.rootSignature, r.pso, r.args });
			const size_t size = unet ? 0 : 4; // the words with the part's size
			if (!k || k->size() < size + 2)
				return false;

			constexpr uint64_t Stock = 3; // RecordUNet and RecordCudaUNet have 0 to 2
			const uint32_t w = (*k)[size], h = (*k)[size + 1];
			std::scoped_lock guard(lock);
			ApplyReuseReset();
			if (unet)
				r.stockDeep = ReuseDeep(r, w, h, Stock, 1, 0);
			else
				(layer == Layer::CoarseIn ? r.stockCoarse : r.stockRefine) = (layer == Layer::CoarseIn ? coarseReuse : refineReuse).Due(
					Mix(Mix(Stock, w) ^ h, TimeKey(r, !r.pair && r.slots > 1)));
		}

		return (r.stockCoarse && layer <= Layer::CoarseConv) || (r.stockRefine && layer == Layer::RefineConv) ||
			(r.stockDeep && layer >= Layer::UNet2 && layer <= Layer::UNet6);
	}

	// XeFG's own U-Net at half its resolution: its dispatches are kept until all twelve are there. True: this one is done with
	bool StockUNet(Recording& r, UINT x, UINT y, UINT z)
	{
		const bool unet = r.shader && PartOf(r.shader->layer) == 2 && r.shader->layer <= Layer::UNet10;
		if (r.captured.empty())
		{
			if (!r.stock || !unet || r.shader->layer != Layer::UNet0 || partOff[2] || !StockHalf(r))
				return false;
			std::scoped_lock guard(lock);
			ComPtr<ID3D12Device> device;
			if (FAILED(r.list->GetDevice(IID_PPV_ARGS(&device))) || !Prepare(device.Get()) || port.scaleFailed || !StockUNetReady(device.Get()))
				return false;
		}
		else if (!unet)
		{
			Fail(r, 2);
			return false;
		}

		r.captured.push_back({ r.shader, r.rootSignature, r.pso, r.args, { x, y, z } });
		if (r.captured.size() < UNetLayers)
			return true;

		auto result = Result::Failed;
		if (IsUNet(r.captured))
		{
			std::scoped_lock guard(lock);
			result = RecordStockUNet(r);
		}
		if (result != Result::Done)
		{
			Fail(r, 2);
			return true;
		}
		r.captured.clear();
		// XeFG's state as it left it
		Apply(r.list, r.rootSignature, r.pso, r.args);
		return true;
	}

	// The time XeFG's flow nets take, as their first layers get it in word 11 of their root constants
	constexpr uint32_t NetTime(float time) { return uint32_t(std::clamp(int(time * 127.0f), 0, 127)); }

	// A time to scale the flows to: the first layer of both flow nets gets 0.5 instead, and the flow upsample the scales
	// from the middle frame's flows to the time's. Just before the dispatch, when the shader and its constants are known
	void Retime(Recording& r)
	{
		if (r.time <= 0.0f || !r.shader || flowUnscaled)
			return;

		const Layer layer = r.shader->layer;
		const bool net = layer == Layer::CoarseIn || layer == Layer::RefineIn;
		if (!net && layer != Layer::FlowUp)
			return;

		if (net)
		{
			// Without the upsample that scales, the nets keep the time
			std::scoped_lock guard(lock);
			if (std::ranges::none_of(shaders, [](const auto& s) { return s.second.layer == Layer::FlowUp; }))
				return;
		}

		for (auto& [index, arg] : r.args)
		{
			if (arg.type != D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS)
				continue;

			if (net)
			{
				if (arg.constants.size() != 12 || arg.constants[11] != NetTime(r.time))
					continue;
				arg.constants[11] = NetTime(0.5f);
				r.retimed++;
			}
			else
			{
				// Only flows of nets that ran at 0.5 are the middle frame's
				if (arg.constants.size() != 13 || r.retimed != 2)
					continue;
				const float scales[2] = { 2.0f * r.time, 2.0f * (1.0f - r.time) };
				memcpy(&arg.constants[1], &scales[0], sizeof(float));
				memcpy(&arg.constants[5], &scales[1], sizeof(float));
				r.scaled = true;

				static bool logged = false;
				if (!std::exchange(logged, true))
					Log::Info("Interpolation time: XeFG's flow nets run at 0.5, their flows are scaled to the frame's time");
			}

			setConstants(r.list, index, UINT(arg.constants.size()), arg.constants.data(), 0);
		}
	}

	// Model 17, where the flow nets and the flow upsample are CM kernels: XeFG makes their pipelines through Intel's
	// driver extension, so their blobs aren't seen, and their time is in constant buffers. Only two of its passes are
	// HLSL, the splat and the stem, and they're the only others that take the time, in root constants.
	//
	// So XeFG gets 0.5 as the whole frame's time (BeginCm), and the splat and the stem get the real one back here. The
	// flows are scaled in place just before the stem reads them. The splat comes before the stem and doesn't tell the time
	// it's for, so it waits for the stem: what the two and the flows get always belongs together.
	//
	// The flow nets are the passes before the splat: the features', only in a pair's first evaluation, then FlowPasses, of
	// which the last is the flow upsample. The pair's other evaluations leave all but that one out: like model 18's it only
	// needs the two buffers the others wrote, which nothing else writes. XeFG's barriers and uploads for the ones left out
	// stay, each buffer just goes from written to read and back once more.
	//
	// Anything unexpected: the frame at hand is XeFG's own at the time it ran at, from the next one on it gets its own
	// times again
	constexpr size_t FlowPasses = 22;

	struct CmPairFlows
	{
		const void* key = nullptr;
		std::array<ID3D12PipelineState*, FlowPasses> pipelines{}; // only compared, the extension's context owns them
	};
	CmPairFlows cmPairFlows; // guarded by lock
	std::atomic<bool> cmOff = false;
	std::atomic<bool> cmShareOff = false;

	void CmFail(std::string_view what)
	{
		if (!cmOff.exchange(true))
			Log::Error("Flow scaling: {}, XeFG's flow nets get each frame's own time from now on", what);
	}

	// A pass's root constants, null unless there are as many as expected
	uint32_t* CmConstants(std::map<UINT, Arg>& args, size_t count)
	{
		for (auto& [index, arg] : args)
			if (arg.type == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS && arg.constants.size() == count)
				return arg.constants.data();
		return nullptr;
	}

	// The pass before the splat was the flow upsample, and what it wrote is what the stem reads
	bool CmScalable(const Recording& r, const uint32_t* stem)
	{
		if (r.before.size() != FlowPasses + (r.first ? 1 : 0) || !r.written || !r.passed->scale)
			return false;

		const auto desc = r.written->GetDesc();
		const uint32_t width = stem[36], height = stem[37], stride = stem[46];
		return desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) &&
			width && height && stride >= width && desc.Width >= uint64_t(stride) * height * 8;
	}

	void CmRecordSplat(Recording& r)
	{
		const auto& c = r.splatPass;
		Apply(r.list, c.rootSignature, padSplat && r.passed->padded ? r.passed->padded.Get() : c.pso, c.args);
		dispatch(r.list, c.groups[0], c.groups[1], c.groups[2]);
		if (!r.held.empty())
			barrier(r.list, UINT(r.held.size()), r.held.data());
	}

	// The flows of one time as those of another
	void CmScale(Recording& r, const uint32_t* stem, float from, float to)
	{
		const uint32_t width = stem[36], height = stem[37], stride = stem[46];
		D3D12_RESOURCE_BARRIER transition{ D3D12_RESOURCE_BARRIER_TYPE_TRANSITION };
		transition.Transition = { r.written, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
			D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
		barrier(r.list, 1, &transition);

		const uint32_t constants[] = { width, height, stride, std::bit_cast<uint32_t>(to / from),
			std::bit_cast<uint32_t>((1.0f - to) / (1.0f - from)) };
		setRootSignature(r.list, r.passed->scaleRootSignature.Get());
		setPipelineState(r.list, r.passed->scale.Get());
		setConstants(r.list, 0, UINT(std::size(constants)), constants, 0);
		setUav(r.list, 1, r.written->GetGPUVirtualAddress());
		dispatch(r.list, (width + 7) / 8, (height + 7) / 8, 1);

		std::swap(transition.Transition.StateBefore, transition.Transition.StateAfter);
		barrier(r.list, 1, &transition);

		static bool logged = false;
		if (!std::exchange(logged, true))
			Log::Info("Flow scaling: XeFG's flow nets run at 0.5, their {}x{} flows are scaled to the frame's time", width,
				height);
	}

	// The splat that waited, and what the stem needs before it. stem: that's the pass XeFG has set up now
	void CmResolve(Recording& r, bool stem)
	{
		constexpr float Middle = 0.5f, Near = 1e-4f;
		const auto isMiddle = [](float time) { return std::abs(time - Middle) < Near; };
		uint32_t* const splatWords = CmConstants(r.splatPass.args, 10);
		uint32_t* const stemWords = stem ? CmConstants(r.args, 51) : nullptr;
		r.pending = false;

		if (const float ran = stemWords ? std::bit_cast<float>(stemWords[50]) : 0.0f; splatWords && ran > 0.0f && ran < 1.0f)
		{
			const bool asked = isMiddle(ran), scalable = CmScalable(r, stemWords);
			// The passes left out ran at 0.5
			const float flows = r.left || asked ? Middle : ran;
			const float base = asked ? Middle : ran;
			const float time = !scalable ? flows : asked ? r.time : ran;

			if (!asked)
				CmFail(std::format("XeFG ran at {:.4f} instead of 0.5", ran));
			else if (!scalable)
				CmFail(std::format("the flows can't be scaled ({} passes before the splat)", r.before.size()));
			r.shareable = asked && scalable;

			if (time != ran)
			{
				// Scales XeFG multiplied by the way from its frame to the next one
				for (uint32_t* words : { splatWords + 4, stemWords + 20 })
					for (uint32_t i = 0; i < 2; i++)
						words[i] = std::bit_cast<uint32_t>(std::bit_cast<float>(words[i]) * ((1.0f - time) / (1.0f - base)));
				stemWords[50] = std::bit_cast<uint32_t>(time);
			}

			CmRecordSplat(r);
			if (std::abs(time - flows) >= Near / 2)
				CmScale(r, stemWords, flows, time);
		}
		else
		{
			CmFail("XeFG's splat and stem aren't the ones it knows");
			CmRecordSplat(r);
		}

		// Back to the pass XeFG has set up
		Apply(r.list, r.rootSignature, r.pso, r.args);
	}

	void CmDispatch(Recording& r, UINT x, UINT y, UINT z)
	{
		if (r.pending)
			CmResolve(r, r.shader && (r.shader->layer == Layer::Stem || r.shader->layer == Layer::StemLow));
		else if (!r.passed && r.splat)
		{
			r.passed = r.splat;
			r.splatPass = { nullptr, r.rootSignature, r.pso, r.args, { x, y, z } };
			r.pending = true;
			return;
		}
		else if (!r.passed)
		{
			const size_t pass = r.before.size();
			r.before.push_back(r.pso);

			if (r.reuse)
			{
				bool same;
				{
					std::scoped_lock guard(lock);
					same = pass < FlowPasses && cmPairFlows.pipelines[pass] == r.pso;
				}

				if (same && pass < FlowPasses - 1)
				{
					r.left = true;
					return;
				}
				// What was left out so far still has the pair's results in its buffers
				if (!same)
				{
					r.reuse = false;
					if (!cmShareOff.exchange(true))
						Log::Error("Flow scaling: XeFG recorded another pass {} than in the pair's first evaluation, every "
							"generated frame runs the flow nets from now on", pass);
				}
			}
		}

		dispatch(r.list, x, y, z);
	}

	// The hooks below run for every list of the class, the game's and other mods' too. Unless XeFG records into it
	// they only tail call the original, so hooks behind them see their caller's return address and no frame of the
	// dll's. The recording's work is in functions of its own, which keep the hooks free of anything needing a frame

	__declspec(noinline) ID3D12PipelineState* SetPipelineStateSeen(ID3D12GraphicsCommandList* list,
		ID3D12PipelineState* pso)
	{
		auto r = On(list);
		if (r)
		{
			r->pso = pso;
			r->splat = nullptr;
			std::scoped_lock guard(lock);
			auto it = shaders.find(pso);
			r->shader = it == shaders.end() ? nullptr : &it->second;
		}
		if (padSplat || (r && r->cm))
		{
			std::scoped_lock guard(splatLock);
			for (const auto& splat : splats)
			{
				if (splat.xefg.Get() != pso)
					continue;
				if (r)
					r->splat = &splat;
				if (padSplat && splat.padded)
					pso = splat.padded.Get();
				break;
			}
		}
		return pso;
	}

	void STDMETHODCALLTYPE HookSetPipelineState(ID3D12GraphicsCommandList* list, ID3D12PipelineState* pso)
	{
		if (On(list) || padSplat)
			pso = SetPipelineStateSeen(list, pso);
		return setPipelineState(list, pso);
	}

	__declspec(noinline) void RootSignatureSeen(Recording& r, ID3D12RootSignature* rootSignature)
	{
		r.rootSignature = rootSignature;
		r.args.clear();
	}

	void STDMETHODCALLTYPE HookSetRootSignature(ID3D12GraphicsCommandList* list, ID3D12RootSignature* rootSignature)
	{
		if (auto r = On(list))
			RootSignatureSeen(*r, rootSignature);
		return setRootSignature(list, rootSignature);
	}

	__declspec(noinline) void ArgSeen(Recording& r, UINT i, D3D12_ROOT_PARAMETER_TYPE type, uint64_t value)
	{
		r.args[i] = { type, value };
	}

	void STDMETHODCALLTYPE HookSetTable(ID3D12GraphicsCommandList* list, UINT i, D3D12_GPU_DESCRIPTOR_HANDLE handle)
	{
		if (auto r = On(list))
			ArgSeen(*r, i, D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE, handle.ptr);
		return setTable(list, i, handle);
	}

	__declspec(noinline) void ConstantsSeen(Recording& r, UINT i, UINT count, const void* values, UINT offset)
	{
		auto& a = r.args[i];
		a.type = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
		if (a.constants.size() < offset + count)
			a.constants.resize(offset + count);
		memcpy(a.constants.data() + offset, values, count * 4);
	}

	__declspec(noinline) void ConstantSeen(Recording& r, UINT i, UINT value, UINT offset)
	{
		auto& a = r.args[i];
		a.type = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
		if (a.constants.size() <= offset)
			a.constants.resize(offset + 1);
		a.constants[offset] = value;
	}

	void STDMETHODCALLTYPE HookSetConstant(ID3D12GraphicsCommandList* list, UINT i, UINT value, UINT offset)
	{
		if (auto r = On(list))
			ConstantSeen(*r, i, value, offset);
		return setConstant(list, i, value, offset);
	}

	void STDMETHODCALLTYPE HookSetConstants(ID3D12GraphicsCommandList* list, UINT i, UINT count, const void* values,
		UINT offset)
	{
		if (auto r = On(list))
			ConstantsSeen(*r, i, count, values, offset);
		return setConstants(list, i, count, values, offset);
	}

	void STDMETHODCALLTYPE HookSetCbv(ID3D12GraphicsCommandList* list, UINT i, D3D12_GPU_VIRTUAL_ADDRESS address)
	{
		if (auto r = On(list))
			ArgSeen(*r, i, D3D12_ROOT_PARAMETER_TYPE_CBV, address);
		return setCbv(list, i, address);
	}

	void STDMETHODCALLTYPE HookSetSrv(ID3D12GraphicsCommandList* list, UINT i, D3D12_GPU_VIRTUAL_ADDRESS address)
	{
		if (auto r = On(list))
			ArgSeen(*r, i, D3D12_ROOT_PARAMETER_TYPE_SRV, address);
		return setSrv(list, i, address);
	}

	void STDMETHODCALLTYPE HookSetUav(ID3D12GraphicsCommandList* list, UINT i, D3D12_GPU_VIRTUAL_ADDRESS address)
	{
		if (auto r = On(list))
			ArgSeen(*r, i, D3D12_ROOT_PARAMETER_TYPE_UAV, address);
		return setUav(list, i, address);
	}

	__declspec(noinline) void DispatchSeen(ID3D12GraphicsCommandList* list, Recording* r, UINT x, UINT y, UINT z)
	{
		if (Profile::open)
			xefgLabel = Profile::XeFGLabel(r->pso, r->shader);
		if (r->cm)
			return CmDispatch(*r, x, y, z);
		if (Shared(*r, x, y, z))
			return;
		Retime(*r);
		if (r->path == Path::None && StockUNet(*r, x, y, z))
			return;

		if (r->own && r->captured.empty() && NativeSeen(*r, x, y, z))
			return;

		if (r->sharp && r->shader && r->captured.empty())
		{
			const Layer layer = r->shader->layer;
			if (layer == Layer::Stem || layer == Layer::StemLow)
			{
				r->stem = { r->shader, r->rootSignature, r->pso, r->args, { x, y, z } };
				{
					std::scoped_lock guard(lock);
					r->mapped = RecordMichauStem(*r);
				}
				// XeFG's state as it left it
				if (r->mapped)
					return Apply(list, r->rootSignature, r->pso, r->args);
			}
			else if (layer == Layer::Blend)
			{
				// valarck: in the dll's own composition where that one runs, so that the warp keeps storing nothing
				const Capture blend{ r->shader, r->rootSignature, r->pso, r->args, { x, y, z } };
				const auto* b = Constants(blend);
				if (ComPtr<ID3D12Device> device; !r->mapped && r->stem.shader && b && b->size() >= 16 &&
					SUCCEEDED(list->GetDevice(IID_PPV_ARGS(&device))) && D3D12OnVk::IsDevice(device.Get()) &&
					D3D12OnVk::SharpComposition(list, r->pso, (*b)[14], (*b)[15] != 0))
				{
					r->blended = true;
					return dispatch(list, x, y, z);
				}

				Result result;
				{
					std::scoped_lock guard(lock);
					result = r->mapped ? RecordMichauBlend(*r, blend) : port.failed ? Result::Failed : RecordBlend(*r, blend);
					// XeFG's debug lines are only in its own blend
					if (r->stem.shader)
						r->stem.shader->blended = result == Result::Done && b && b->size() > 15 && !(*b)[15];
				}
				if (r->still)
					Plugin::CleanUiRuns(5);
				else if (r->mapped)
					Plugin::CleanUiRuns(0);
				if (result == Result::Failed)
				{
					static bool logged = false;
					if (!std::exchange(logged, true))
						Log::Warn("Sharp blend: XeFG's passes weren't as expected, XeFG's own blend runs");
				}
				Plugin::options.sharpActive = result == Result::Done ? 1 : 0;
				// XeFG's blend reads the warps that the stem by the motion map didn't store: XeFG's own stem stores them first
				if (result != Result::Done && r->mapped)
				{
					Apply(list, r->stem.rootSignature, r->stem.pso, r->stem.args);
					dispatch(list, r->stem.groups[0], r->stem.groups[1], r->stem.groups[2]);
					UavBarrier(list);
					Apply(list, r->rootSignature, r->pso, r->args);
				}
				if (result != Result::Done)
					dispatch(list, x, y, z);
				else
					Apply(list, r->rootSignature, r->pso, r->args);
				r->blended = true;
				return;
			}
		}

		if (r->path == Path::None)
		{
			if (!StockReused(*r))
				dispatch(list, x, y, z);
			return;
		}

		// A dispatch that isn't of the part being captured: the part is incomplete and must run before it
		if (!r->captured.empty() &&
			(!r->shader || r->shader->layer >= Layer::FlowUp || PartOf(r->shader->layer) != PartOf(r->captured.front().shader->layer)))
		{
			Fail(*r, PartOf(r->captured.front().shader->layer));
			// What was left out above while the part was open. The composition may need XeFG's warp
			if (r->own && NativeSeen(*r, x, y, z))
				return;
		}

		if (!r->shader || r->shader->layer >= Layer::FlowUp || partOff[PartOf(r->shader->layer)] ||
			!Ports(r->path, PartOf(r->shader->layer)))
			return dispatch(list, x, y, z);

		r->captured.push_back({ r->shader, r->rootSignature, r->pso, r->args, { x, y, z } });
		// The last dispatch of a part: a head, or the U-Net's second 35852
		const Layer layer = r->shader->layer;
		const bool unet = layer == Layer::UNet9 && r->captured.size() == UNetLayers;
		if (layer != Layer::CoarseHead && layer != Layer::RefineHead && !unet)
			return;

		auto result = Result::Failed;
		{
			std::scoped_lock guard(lock);
			if (!port.failed)
				result = layer == Layer::CoarseHead ? IsPart(r->captured, Layer::CoarseIn) ? RecordCoarse(*r) : Result::Failed :
					layer == Layer::RefineHead ? IsPart(r->captured, Layer::RefineIn) ? RecordRefine(*r) : Result::Failed :
					IsUNet(r->captured) ? RecordUNet(*r) : Result::Failed;
		}

		partPorted[PartOf(layer)] = result == Result::Done;
		if (result == Result::NotReady)
		{
			// The kernels are being created, XeFG's own shaders run meanwhile
			Replay(*r);
		}
		else if (result == Result::Failed)
		{
			Fail(*r, PartOf(layer));
			return;
		}

		r->captured.clear();
		// XeFG's state as it left it
		Apply(list, r->rootSignature, r->pso, r->args);
	}

	void STDMETHODCALLTYPE HookDispatch(ID3D12GraphicsCommandList* list, UINT x, UINT y, UINT z)
	{
		if (auto r = On(list))
			return DispatchSeen(list, r, x, y, z);
		// Any other thread's too: nothing of the profile's is theirs to read
		return dispatchRaw(list, x, y, z);
	}

	void Hook(ID3D12GraphicsCommandList* list)
	{
		// ponytail: patches the shared vtable of each command list class XeFG records into for good, other lists pass
		// through
		static constexpr VtableHooks::Classes<Methods>::Hooks hooks{
			{ "SetPipelineState", &HookSetPipelineState }, { "SetComputeRootSignature", &HookSetRootSignature },
			{ "SetComputeRootDescriptorTable", &HookSetTable }, { "SetComputeRoot32BitConstant", &HookSetConstant },
			{ "SetComputeRoot32BitConstants", &HookSetConstants }, { "SetComputeRootConstantBufferView", &HookSetCbv },
			{ "SetComputeRootShaderResourceView", &HookSetSrv }, { "SetComputeRootUnorderedAccessView", &HookSetUav },
			{ "Dispatch", &HookDispatch },
		};
		const size_t count = listClasses.Size();
		if (!listClasses.Hook(list, D3D12Vtables::GraphicsCommandListMethods, hooks))
		{
			if (!off.exchange(true))
				Log::Warn("Network port: XeFG records into a command list class that can't be hooked ({} are), not ported", count);
		}
		else if (count > 0 && listClasses.Size() > count)
			Log::Info("Network port: XeFG records into another command list class ({} so far)", listClasses.Size());
	}

	// 0 in an environment variable of the dll's turns something off for good
	bool TurnedOff(const char* variable, const char* what)
	{
		char setting[8]{};
		const bool zero = GetEnvironmentVariableA(variable, setting, sizeof(setting)) && setting[0] == '0';
		if (zero)
			Log::Info("{} ({}=0)", what, variable);
		return zero;
	}

	bool OwnFlowTime()
	{
		static const bool own = TurnedOff("DLSSG_TO_XEFG_FLOW_TIME", "Interpolation time: XeFG's flow nets get the frame's time");
		return own;
	}

	// Until End, XeFG's splat on list is the dll's
	void PadSplat(ID3D12GraphicsCommandList* list)
	{
		static const bool own = TurnedOff("DLSSG_TO_XEFG_PADDED_SPLAT", "Half-res motion vectors: XeFG's own splat");
		if (own || !list)
			return;

		Hook(list);
		padSplat = true;
	}

	// Pairs XeFG released its pipeline of (only this list holds it): XeFG's previous contexts'
	void DropSplats()
	{
		std::scoped_lock guard(splatLock);
		std::erase_if(splats, [](const Splat& s) { s.xefg->AddRef(); return s.xefg->Release() == 1; });
	}

	// The same of the shaders, with lock held
	void DropShaders()
	{
		for (auto it = shaders.begin(); it != shaders.end();)
		{
			it->second.pso->AddRef();
			it = it->second.pso->Release() == 1 ? shaders.erase(it) : std::next(it);
		}
	}
} // namespace

void NetworkPort::OnPipeline(ID3D12PipelineState* pso, ID3D12RootSignature* xefgRootSignature, const void* blob, size_t size)
{
	if (!pso || !blob || creatingKernel)
		return;

	const uint64_t hash = Fnv(blob, size);
	Profile::Pipeline(pso, size, hash);

	for (const auto& known : SplatShaders)
	{
		if (known.size != size || known.hash != hash)
			continue;

		ComPtr<ID3D12Device> device;
		if (FAILED(pso->GetDevice(IID_PPV_ARGS(&device))))
			return;

		const auto create = [&device](const void* signature, size_t signatureSize, std::span<const uint8_t> shader,
			ComPtr<ID3D12RootSignature>& rootSignature, ComPtr<ID3D12PipelineState>& pipeline)
			{
				D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
				desc.CS = { shader.data(), shader.size() };
				creatingKernel = true;
				const bool created = SUCCEEDED(device->CreateRootSignature(0, signature, signatureSize,
					IID_PPV_ARGS(&rootSignature))) && (desc.pRootSignature = rootSignature.Get(), true) &&
					SUCCEEDED(device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pipeline)));
				creatingKernel = false;
				return created;
			};

		Splat splat{ pso };

		// It runs under the root signature XeFG sets, which has to be the very one it's created with. The one in XeFG's shader
		// can be another: ReShade addons like RenoDX add parameters to those created through ReShade's device
		D3D12_COMPUTE_PIPELINE_STATE_DESC desc{ xefgRootSignature, { known.padded.data(), known.padded.size() } };
		creatingKernel = true;
		const bool padded = xefgRootSignature && SUCCEEDED(device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&splat.padded)));
		creatingKernel = false;

		if (!padded)
			Log::Warn("Padded motion vector splat: the pipeline couldn't be created, XeFG's own is used");

		if ((known.cmFlows || CmFlowsOnHlsl()) &&
			!create(XeFGFlowScale, sizeof(XeFGFlowScale), XeFGFlowScale, splat.scaleRootSignature, splat.scale))
			Log::Warn("Flow scaling: the pipeline couldn't be created, XeFG's flow nets get each frame's time");

		std::scoped_lock guard(splatLock);
		splats.push_back(std::move(splat));
		// Not the end of it: Faster splat goes by the known shader too
		break;
	}

	if (off)
		return;
	const Known* known = nullptr;
	for (const auto& k : KnownShaders)
		if (k.size == size && !known && hash == k.hash)
			known = &k;

	{
		std::scoped_lock guard(lock);
		if (seen.size() < MaxSeen && !std::ranges::any_of(seen, [&](const Seen& s) { return s.size == size && s.hash == hash; }))
			seen.push_back({ size, hash, known != nullptr });
	}

	if (!known)
		return;

	Shader shader{ known->layer, known->clamp, {}, size == 6108, pso, known };
	ComPtr<ID3D12VersionedRootSignatureDeserializer> deserializer;
	const D3D12_VERSIONED_ROOT_SIGNATURE_DESC* desc = nullptr;
	if (FAILED(D3D12CreateVersionedRootSignatureDeserializer(blob, size, IID_PPV_ARGS(&deserializer))) ||
		FAILED(deserializer->GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION_1_1, &desc)))
		return;

	for (UINT i = 0; i < desc->Desc_1_1.NumParameters; i++)
	{
		const auto& rp = desc->Desc_1_1.pParameters[i];
		Param param{ rp.ParameterType };
		if (rp.ParameterType == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE)
		{
			UINT offset = 0;
			for (UINT k = 0; k < rp.DescriptorTable.NumDescriptorRanges; k++)
			{
				const auto& range = rp.DescriptorTable.pDescriptorRanges[k];
				if (range.OffsetInDescriptorsFromTableStart != D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND)
					offset = range.OffsetInDescriptorsFromTableStart;
				param.ranges.push_back({ range.RangeType, range.BaseShaderRegister, range.NumDescriptors,
					range.RegisterSpace, offset });
				offset += range.NumDescriptors;
			}
		}
		else if (rp.ParameterType == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS)
			param.reg = rp.Constants.ShaderRegister, param.space = rp.Constants.RegisterSpace;
		else
			param.reg = rp.Descriptor.ShaderRegister, param.space = rp.Descriptor.RegisterSpace;
		shader.params.push_back(std::move(param));
	}

	std::scoped_lock guard(lock);
	if (known->layer >= Layer::UNet0 && known->layer <= Layer::UNet10 && !stockLayers.contains(known->layer))
	{
		const auto* bytes = static_cast<const uint8_t*>(blob);
		stockLayers[known->layer] = std::make_shared<const std::vector<uint8_t>>(bytes, bytes + size);
	}
	shaders[pso] = std::move(shader);
}

void NetworkPort::Release(ID3D12Device* device)
{
	Profile::Release(device);

	{
		// Their Vulkan objects can't outlive the device, whatever else keeps the pipelines alive. Not only when the port
		// ran on it: the splats are kept without it too
		std::scoped_lock guard(splatLock);
		std::erase_if(splats, [device](const Splat& s)
			{
				ComPtr<ID3D12Device> owner;
				return SUCCEEDED(s.xefg->GetDevice(IID_PPV_ARGS(&owner))) && owner.Get() == device;
			});
	}

	{
		std::scoped_lock guard(lock);
		vulkanFailures.erase(device);
		// The same goes for XeFG's pipelines, which are kept for whatever records them next
		std::erase_if(shaders, [device](const auto& s)
			{
				ComPtr<ID3D12Device> owner;
				return SUCCEEDED(s.second.pso->GetDevice(IID_PPV_ARGS(&owner))) && owner.Get() == device;
			});
		if (port.device == device)
		{
			port = Port{};
			Plugin::options.acoDxAvailable = false;
			Plugin::options.acoDxWrong = false;
			Plugin::options.acoDxStatus = 0;
			Plugin::acoStatus = 0;
			Plugin::acoUNet = 0;
			Plugin::acoUNetFailed = false;
			generation++;
			for (auto& part : partOff)
				part = false;
			natives.clear();
		}
	}

	// Its kernels still queued, and the one the worker may be creating, also when the port is on another device by now
	std::unique_lock guard(queue.mutex);
	queue.total -= uint32_t(std::erase_if(queue.jobs, [device](const Job& job)
		{
			if (job.device.Get() != device)
				return false;
			queue.pending.erase({ job.generation, job.blob.data });
			return true;
		}));
	if (queue.jobs.empty() && !queue.busy)
		queue.total = queue.done = 0;
	queue.idle.wait(guard, [device] { return !queue.busy || queue.device != device; });
}

void NetworkPort::LogDevice(ID3D12Device* device, ID3D12Resource* input)
{
	static ID3D12Device* logged = nullptr;
	if (std::exchange(logged, device) == device || D3D12OnVk::IsDevice(device))
		return;
	D3D12_HEAP_PROPERTIES heap{};
	D3D12_HEAP_FLAGS flags{};
	const bool known = input && SUCCEEDED(input->GetHeapProperties(&heap, &flags));
	Log::Info("{}. The game's motion vectors {}, d3d11.dll {}", Runtime(device), !known ? "of an unknown heap" : flags & D3D12_HEAP_FLAG_SHARED ?
		"shared with another device or API" : "not shared", GetModuleHandleW(L"d3d11.dll") ? "loaded" : "not loaded");
}

void NetworkPort::Trim()
{
	struct Held
	{
		Part parts[3];
		std::vector<ComPtr<ID3D12Resource>> retired;
		std::vector<std::unique_ptr<Native>> images;
	};
	auto held = std::make_shared<Held>();
	{
		std::scoped_lock guard(lock);
		if (!port.dxilDots) // no device yet, or it's D3D12OnVk's
			return;
		held->parts[0] = std::exchange(port.coarse, {}), held->parts[1] = std::exchange(port.refine, {});
		held->parts[2] = std::exchange(port.unet, {});
		for (auto& entry : port.aco)
			if (entry)
				DeferredDestroy::Add(std::move(entry), port.lastUse);
		for (auto& side : port.acoUNet)
			for (auto& set : side)
				for (auto& entry : set)
					if (entry)
						DeferredDestroy::Add(std::move(entry), port.lastUse);
		if (port.acoPipelines)
			DeferredDestroy::Add(std::move(port.acoPipelines), port.lastUse);
		port.refineKept = false;
		port.acoCoarse = false;
		Plugin::options.acoDxStatus = 0;
		Plugin::acoUNet = 0;
		if (port.acoChecks.direct)
			DeferredDestroy::Add(std::move(port.acoChecks.direct), port.lastUse);
		ReleaseAcoChecks();
		held->retired = std::exchange(port.retired, {});
		held->images = std::exchange(natives, {});
		// At Shutdown the GPU may still be at the last evaluation
		if (port.lastUse && !port.lastUse())
			DeferredDestroy::Add(std::move(held), port.lastUse);
	}
	held.reset(); // outside the lock
	ResetReuse();
	Log::Info("Network port: not in use, its memory is given back");
}

NetworkPort::OwnFailures NetworkPort::OwnPassesFailed()
{
	std::scoped_lock guard(lock);
	const uint32_t failed = port.nativeFailed;
	return { (failed & OwnWarps) != 0, (failed & OwnSplat) != 0, (failed & CleanUiNeeds(Plugin::options.sharpBlend)) != 0, port.fastFailed, (failed & OwnSharper) != 0,
		(failed & OwnSharperHudless) != 0, (failed & OwnQuads) != 0, (failed & OwnPixels) != 0, port.networkFailed, port.sharpFailed, port.scaleFailed };
}

bool NetworkPort::AcoKernel(const void* blob)
{
	const auto matches = [blob](const auto& k) { return k.blob == blob; };
	return blob == AcoUp || std::ranges::any_of(AcoKernels, matches) || std::ranges::any_of(AcoDeepKernels, matches);
}

uint32_t NetworkPort::SubgroupSize(const void* blob)
{
	for (const auto& table : PortDotConvs)
		for (const auto& kind : table)
			for (const auto& conv : kind)
				if (conv.blob == blob)
					return conv.LANES;
	for (const auto& table : PortUNetDotLayers)
		for (const auto& sizeClass : table)
			for (const auto& layer : sizeClass)
				if (layer.blob == blob)
					return layer.LANES;
	for (const auto& layer : TunedUNetLayers)
		if (layer.variant.blob == blob)
			return layer.variant.LANES;
	for (const auto& conv : TunedFlowConvs)
		if (conv.blob == blob)
			return conv.LANES;
	// valarck: the reduced resolution U-Net's first and last layers
	for (const auto& table : TunedUNetScaleLayers)
		for (const auto& layers : table)
			for (const auto* layer : { &layers.first, &layers.last })
				if (layer->blob == blob)
					return layer->LANES;
	return 32;
}

bool NetworkPort::MatricesFailed(ID3D12Device* device)
{
	std::scoped_lock guard(lock);
	if (port.device == device)
		return port.matrixTest == MatrixTest::Failed;
	const auto it = vulkanFailures.find(device);
	return it != vulkanFailures.end() && it->second.matrices;
}

bool NetworkPort::CudaFailed(ID3D12Device* device)
{
	std::scoped_lock guard(lock);
	if (port.device == device)
		return CudaUnavailable();
	const auto it = vulkanFailures.find(device);
	return it != vulkanFailures.end() && it->second.cuda;
}

uint32_t NetworkPort::PortedParts()
{
	uint32_t count = 0;
	for (const auto& ported : partPorted)
		count += ported;
	return count;
}

NetworkPort::KernelProgress NetworkPort::Progress()
{
	const uint32_t total = queue.total, done = (std::min)(uint32_t(queue.done), total);
	return { done, total };
}

std::span<const uint8_t> NetworkPort::Replacement(ID3D12Device* device, const void* blob, size_t size)
{
	if (!blob)
		return {};

	for (const auto& stem : StemShaders)
	{
		if (stem.size != size || Fnv(blob, size) != stem.hash)
			continue;

		const bool own = !stemOff && ForRdna4(device, "DLSSG_TO_XEFG_STEM");
		static bool logged = false;
		if (!std::exchange(logged, true))
			Log::Info("Stem: {} shader", own ? "the dll's" : "XeFG's own");
		return own ? stem.own : std::span<const uint8_t>{};
	}

	if (!flowUnscaled)
		for (const auto& k : KnownShaders)
			if (k.layer == Layer::FlowUp && k.size == size && Fnv(blob, size) == k.hash)
				return XeFGFlowUp;

	return {};
}

void NetworkPort::ReplacementFailed(std::span<const uint8_t> replacement, const char* why)
{
	const bool flow = replacement.data() == XeFGFlowUp;
	Log::Warn("{}: {}, using XeFG's shader", flow ? "Flow upsample" : "Stem", why);
	(flow ? flowUnscaled : stemOff) = true;
}

void NetworkPort::ResetReuse()
{
	reuseReset = true;
}

NetworkPort::HeapScope::HeapScope(ID3D12Device* device, bool on)
{
	constexpr size_t Slot = 14;
	static_assert(std::string_view(D3D12Vtables::DeviceMethods[Slot]) == "CreateDescriptorHeap");
	static constexpr VtableHooks::Classes<1>::Hooks hooks{ { "CreateDescriptorHeap", &HookCreateDescriptorHeap } };
	if (!on)
		return;
	if (!deviceClasses.Hook(device, D3D12Vtables::DeviceMethods, hooks))
	{
		Log::Warn("Rewritten warp: the device's class can't be hooked, not on this one");
		return;
	}
	// A hook over the dll's calls it. But whoever took one out may have put back what was there before both
	std::scoped_lock guard(VtableHooks::lock);
	if (auto** vtable = *reinterpret_cast<void***>(device); vtable[Slot] == deviceClasses.Original(device, 0))
		VtableHooks::Patch(vtable, Slot, reinterpret_cast<void*>(&HookCreateDescriptorHeap));
	heapScope = true;
	heapSeen = false;
}

NetworkPort::HeapScope::~HeapScope()
{
	if (std::exchange(heapScope, false) && !heapSeen)
		Log::Warn("Rewritten warp: XeFG's descriptor heap wasn't created by the dll's hook, another mod's may be over it. XeFG's own passes run");
}

void NetworkPort::Begin(ID3D12GraphicsCommandList* list, Path path, float time, Pair pair, bool paddedSplat, bool sharp, OwnPasses own,
	bool stock)
{
	wroteOutput = false;
	// A new pair of real frames (every evaluation at 2X), whatever this evaluation records
	if (pair.first || !pair.key)
		pairTick++;

	for (uint32_t part = 0; part < Parts; part++)
		if (!Ports(path, part))
			partPorted[part] = false;

	if (paddedSplat)
		PadSplat(list);
	DropSplats();

	{
		// Whatever this evaluation turns out to record, a pair's first one ends the flows of the pair before
		std::scoped_lock guard(lock);
		++recordingNumber;
		// What failed on another device may work on this one, also a part or an option that wouldn't ask for its kernels again
		if (ComPtr<ID3D12Device> device; (port.nativeFailed || std::ranges::any_of(partOff, [](const auto& off) { return off.load(); })) && list &&
			port.device && SUCCEEDED(list->GetDevice(IID_PPV_ARGS(&device))) && port.device != device.Get())
			Prepare(device.Get());
		DropShaders();
		if (pair.first || !pair.key)
			pairFlows = {};
	}

	static const bool disabled = TurnedOff("DLSSG_TO_XEFG_PORT", "Network port: off");

	if (disabled)
		path = Path::None;
	if (OwnFlowTime())
		time = 0.0f;

	const auto& o = Plugin::options;
	stock = stock && (o.coarseReuse > 1 || o.refineReuse > 1 || o.deepReuse > 1 || o.unetScale == 2 || o.unetSideHalf);
	if (off || (path == Path::None && time <= 0.0f && !sharp && !own.on && !stock) || !list)
		return;

	Hook(list);
	if (off)
		return;
	// The dll's own passes go by XeFG's barriers too
	if (own.on && !BarrierHook::Install(list))
		own.on = false;

	// Before XeFG sets anything on the list: the self-test leaves its own pipeline and root signature there
	if (path == Path::CooperativeMatrix && !MatricesTested(list))
		path = Path::None;
	// The same for the CUDA kernels' self-test, whose launches leave nothing on the list
	if (path == Path::Cuda && !CudaTested(list))
		path = Path::None;
	if (path == Path::None)
		for (auto& ported : partPorted)
			ported = false;
	if (path == Path::None && time <= 0.0f && !sharp && !own.on && !stock)
		return;

	auto& r = current;
	r = Recording{ list, path, time };
	r.allowAco = (path == Path::DotProduct || path == Path::AmdIntrinsics) && Plugin::options.UseDedicatedAco();
	r.slot = pair.index, r.slots = (std::max)(pair.count, 1u);
	r.stock = stock && path == Path::None;
	r.sharp = sharp;
	r.own = own.on, r.uiPair = own.on ? own.uiPair : 0;
	r.uiBare[0] = own.uiBare[0], r.uiBare[1] = own.uiBare[1];
	r.stillUi = own.stillUi, r.stillFirst = pair.first;
	r.output = own.on && r.allowAco && AcoMatrices(path) ? own.output : nullptr;
	recording = &r;
	Profile::Begin(list);

	std::scoped_lock guard(lock);
	CollectAcoCheck();
	CollectComposeCheck();
	r.allowAco = r.allowAco && !port.acoWrong;
	port.acoBudget = 1; // each one keeps the game's thread waiting for the driver. DXIL runs until a set is complete
	// Turned on again in the menu: what was measured before may have been in another moment of the game. Not while Measure
	// turns the options on and off, whose times are to be those of the choice made
	if (!Timing::MeasureState().running && !std::exchange(port.acoOn, r.allowAco) && r.allowAco)
	{
		port.acoMade = {};
		for (auto* test : { &port.coarseTest, &port.refineTest, &port.unetTest[0], &port.unetTest[1], &port.composeTest })
			test->Restart();
	}
	{
		const auto regular = [](const AcoTest& test) { return test.trial.done && !test.trial.selected; };
		// RDNA 3 and 4: some of it still has to be compared or timed, for which the regular kernels run most of the time
		const bool settling = (!port.coarseTest.trial.done && !port.acoFlowRejected[0]) || (!port.refineTest.trial.done && !port.acoFlowRejected[1]) ||
			(!port.unetTest[0].trial.done && !port.acoUNetRejected[0]) || std::exchange(port.composeSettling, false);
		Plugin::options.acoDxMeasuring = r.allowAco && AcoMatrices(path) && settling;
		Plugin::options.acoDxSlower = r.allowAco && regular(port.coarseTest) && regular(port.refineTest) && regular(port.unetTest[0]);
	}
	if (time > 0.0f && !shareOff)
	{
		r.pair = pair.key;
		// The buffers hold flows of nets that ran at 0.5, which is what the flow upsample scales
		if (!pair.first && pair.key && pairFlows.key == pair.key && pairFlows.dispatches)
			r.reuse = true, r.retimed = 2, r.span = pairFlows.dispatches;
	}
	std::erase_if(natives, [](const auto& n) { n->heap->AddRef(); return n->heap->Release() == 1; });
	// Until now the last evaluation's list may have used them, which the GPU hasn't run yet
	for (auto& resource : port.retired)
		DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(resource)));
	port.retired.clear();
}

bool NetworkPort::CmFlowsOnHlsl()
{
	static const bool on = []
		{
			char setting[8]{};
			return GetEnvironmentVariableA("DLSSG_TO_XEFG_CM_FLOWS", setting, sizeof(setting)) && strcmp(setting, "18") == 0;
		}();
	return on;
}

bool NetworkPort::Wrote() { return wroteOutput; }

float NetworkPort::BeginCm(ID3D12GraphicsCommandList* list, float time, Pair pair, bool paddedSplat)
{
	wroteOutput = false;
	for (auto& ported : partPorted)
		ported = false;

	if (paddedSplat)
		PadSplat(list);
	DropSplats();

	const auto isStem = [](const auto& s) { return s.second.layer == Layer::Stem || s.second.layer == Layer::StemLow; };
	const auto scales = [](const Splat& s) { return s.scale != nullptr; };
	{
		std::scoped_lock guard(lock, splatLock);
		++recordingNumber;
		DropShaders();
		if (pair.first || !pair.key)
			cmPairFlows = {};

		// Without the two passes that need the time back XeFG keeps it
		if (!list || time <= 0.0f || OwnFlowTime() || cmOff || std::ranges::none_of(shaders, isStem) ||
			std::ranges::none_of(splats, scales))
			return 0.0f;
	}

	Hook(list);
	if (off)
		return 0.0f;
	BarrierHook::Install(list);

	auto& r = current;
	r = Recording{ list, Path::None, time };
	r.cm = true;
	r.first = pair.first;
	recording = &r;

	std::scoped_lock guard(lock);
	if (!cmShareOff)
	{
		r.pair = pair.key;
		r.reuse = !pair.first && pair.key && cmPairFlows.key == pair.key;
	}
	return 0.5f;
}

// XeFG makes what a pass wrote readable right after it. The splat's barriers wait with it
bool NetworkPort::TakeBarriers(ID3D12GraphicsCommandList* list, UINT count, const D3D12_RESOURCE_BARRIER* barriers)
{
	auto r = On(list);
	if (!r)
		return false;
	// What follows the warp and the splat that the dll's own passes took
	if (r->after)
		r->after->insert(r->after->end(), barriers, barriers + count);
	if (!r->cm)
		return false;

	if (r->pending)
	{
		r->held.insert(r->held.end(), barriers, barriers + count);
		return true;
	}

	for (UINT i = 0; i < count && !r->passed; i++)
		if (barriers[i].Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION &&
			barriers[i].Transition.StateBefore == D3D12_RESOURCE_STATE_UNORDERED_ACCESS &&
			barriers[i].Transition.StateAfter == D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)
			r->written = barriers[i].Transition.pResource;
	return false;
}

void NetworkPort::End()
{
	padSplat = false;

	if (recording && recording->cm)
	{
		auto& r = *std::exchange(recording, nullptr);
		if (r.pending)
			CmResolve(r, false);
		if (!r.passed && !r.before.empty())
			CmFail("XeFG's splat isn't one it knows");

		std::scoped_lock guard(lock);
		if (r.first && r.pair && r.shareable && !cmOff)
		{
			cmPairFlows.key = r.pair;
			std::ranges::copy(r.before | std::views::drop(1), cmPairFlows.pipelines.begin());
		}
		return;
	}

	if (recording && recording->pair)
	{
		auto& r = *recording;
		// XeFG never got to the flow upsample
		if (r.reuse && r.between)
			Unshare(r);

		std::scoped_lock guard(lock);
		if (!r.reuse && !r.between && r.span && r.retimed == 2 && r.scaled && !shareOff)
			pairFlows = { r.pair, r.span };
		else if (!r.left)
			pairFlows = {};
	}

	// An evaluation XeFG records nothing in, after a cut for one, has no stem either
	if (recording && recording->sharp && recording->stem.shader)
	{
		if (!recording->blended)
			recording->stem.shader->blended = false;
		// Not for an evaluation or two that XeFG skips
		static uint32_t without = 0; // in a row
		without = recording->blended ? 0 : without + 1;
		if (without == 30)
			Log::Warn("Sharp blend: XeFG's blend hasn't been seen in {} evaluations: it isn't one it knows, or XeFG skips them", without);
	}

	if (recording && !recording->captured.empty())
	{
		// XeFG stopped in the middle of a ported part: that part is XeFG's from here on, the others stay
		Log::Error("Network port: {} of XeFG's dispatches left over, recording them", recording->captured.size());
		partOff[PartOf(recording->captured.front().shader->layer)] = true;
		Replay(*recording);
		Apply(recording->list, recording->rootSignature, recording->pso, recording->args);
	}
	if (recording && recording->tail.on)
	{
		// XeFG's composition never came
		std::scoped_lock guard(lock);
		LateTail(*recording);
		Apply(recording->list, recording->rootSignature, recording->pso, recording->args);
	}
	if (recording)
		D3D12OnVk::FinishOptical(recording->list);
	Profile::End();
	recording = nullptr;
}

void NetworkPort::Camera(const float forward[3], const float right[3])
{
	std::scoped_lock guard(cameraLock);
	auto& c = cameraMotion;
	const bool axes = forward[0] != 0.0f || forward[1] != 0.0f || forward[2] != 0.0f;
	if (axes && c.axes)
	{
		for (int i = 0; i < 3; i++)
		{
			c.turn[i] = forward[i] - c.forward[i];
			c.turn[3 + i] = right[i] - c.right[i];
		}
		// valarck: the average of the last 3 turns, of as many as there are since the axes came
		std::copy(c.turn, c.turn + 6, c.history[c.turns++ % 3]);
		const uint32_t n = (std::min)(c.turns, 3u);
		for (int i = 0; i < 6; i++)
		{
			float sum = 0.0f;
			for (uint32_t k = 0; k < n; k++)
				sum += c.history[k][i];
			c.smooth[i] = sum / float(n);
		}
		if (!c.valid)
			Log::Info("Reuse: the game gives the camera's axes, reuse follows its turns");
		c.valid = true;
	}
	else
		c.valid = false, c.turns = 0;
	c.axes = axes;
	std::copy(forward, forward + 3, c.forward);
	std::copy(right, right + 3, c.right);
}
