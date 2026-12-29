#pragma once

#include "D3D12OnVk.h"

#include <d3d12.h>

#include <cstdint>

// Finds the int8 matrix units and dot products the network port's kernels (NetworkPort) can run on, and hooks the
// creation of XeFG's pipelines for it. Two ways to reach the matrix units on native D3D12:
// - AMD's driver extension (shader intrinsics), where it reports int8 16x16x16 wave matrices and a one-time
//   multiply-accumulate on the game's device gives a register layout there are kernels for (AmdLayout).
//   DLSSG_TO_XEFG_WMMA_SELFTEST=0 skips that test and trusts the reported properties
// - Shader Model 6.10 LinAlg, where the D3D12 runtime (Agility SDK 1.621+) and driver have int8 wave32 matrices in a
//   shape the kernels are written for (LinAlgShape), any vendor
// DLSSG_TO_XEFG_WMMA=0 turns both off for good. Without wave matrices the network port can run on int8 dot products
// (Shader Model 6.6), see Support::dots
namespace WaveMatrix
{
	// Build 31 defaults by actual PCI vendor/device, without DXGI spoofing.
	bool GroupedPasses(uint32_t ids);
	// The same for the motion map, where RDNA 2 keeps the kernel written for it: a single wave of 64 per group instead of four
	bool GroupedMotionMap(uint32_t ids);
	// AMD's RDNA2, by the PCI device id alone
	bool IsRdna2(uint32_t device);

	enum class Path : int32_t
	{
		None, // XeFG's own shaders
		AmdIntrinsics,
		LinAlg,
		CooperativeMatrix, // VK_KHR_cooperative_matrix, D3D12OnVk devices
		DotProduct,        // int8 dot products, SPIR-V on D3D12OnVk devices, DXIL on others
		Cuda,              // NVIDIA's tensor cores through CUDA kernels in the command list (NvCuda.h), native D3D12 and
		                   // D3D12OnVk devices: the network port's convolutions, the rest of it as DotProduct's DXIL kernels
	};

	// How AMD's int8 16x16x16 wave32 matrices (the driver extension's intrinsics) fill the lanes' registers:
	// - Rdna4: lane l holds row / column l % 16 of A / B with K bytes (l / 16) * 8 .. + 7, and accumulator rows
	//   (l / 16) * 8 + r in dword r
	// - Rdna3: lane l holds row / column l % 16 with all 16 K bytes (the other half of the wave repeats it), and
	//   accumulator rows 2 * r + l / 16 in dword r
	// - Rdna3Emulated: the Rdna3 kernels with the multiply computed by wave reads, on any GPU (dev builds)
	enum class AmdLayout : int32_t
	{
		None,
		Rdna4,
		Rdna3,
		Rdna3Emulated,
	};

	// The LinAlg int8 wave32 matrices the kernels use, A (M x K) x B (K x N):
	// - M16K16N16: AMD, Intel
	// - M16K32N8: NVIDIA
	// - M16K32N8Emulated: the 16x32x8 kernels with their matrices made of 16x16x16 ones (dev builds,
	//   DLSSG_TO_XEFG_LINALG_SHAPE=k32emu)
	enum class LinAlgShape : int32_t
	{
		None,
		M16K16N16,
		M16K32N8,
		M16K32N8Emulated,
	};

	// Which tile configurations the 16x32x8 kernels run in, each measured on one GPU: Rtx30 on an RTX 3080 Ti, Rtx50
	// on an RTX 5090 D. An RTX 5060 Ti is 4 to 5% off its best with Rtx30 and 7 to 15% off with Rtx50, so only the
	// RTX 5090's chip (PCI devices 0x2B80 to 0x2BFF) gets Rtx50; DLSSG_TO_XEFG_LINALG_TUNING=rtx30 / rtx50 picks one
	enum class LinAlgTuning : int32_t
	{
		Rtx30,
		Rtx50,
	};

	struct Support
	{
		bool amdIntrinsics = false;
		bool linAlg = false;
		// The network port's DXIL dot product kernels (dot4add_i8packed, [WaveSize]): Shader Model 6.6 and waves of
		// their size. D3D12 doesn't say whether the GPU accelerates the dot products, so they're Preferred (what Auto
		// runs) only on RDNA2, where they were made for: on vkd3d-proton found as on Vulkan from the Vulkan device
		// behind it (D3D12OnVk::GpuDotProducts, RADV only), else by the PCI device id the kernel-mode driver reports,
		// which adapter spoofers don't change. Waves of 32 there (64 on GFX11 on vkd3d-proton). DLSSG_TO_XEFG_DOT and
		// DLSSG_TO_XEFG_DOT_WAVE as on Vulkan (D3D12OnVk::DotSettings)
		D3D12OnVk::DotSupport dots;
		// The network port's CUDA kernels: an NVIDIA GPU with tensor cores and a driver with NVAPI's cubin calls
		// (NvCuda::Supported). What Auto runs where they are there
		bool cuda = false;
	};

	// Hooks device's compute pipeline creation, once per process: for Scope
	bool HookPipelines(ID3D12Device* device);

	// What device can, checked once per process. The first time it can do either, enables AMD's shader intrinsics on
	// it where those work. HookPipelines too
	Support Prepare(ID3D12Device* device);

	// The register layout the AMD intrinsics were found to have (None: not usable), after Prepare
	AmdLayout Layout();

	// The LinAlg matrices found on the device (None: no LinAlg), after Prepare
	LinAlgShape LinAlg();

	// The tile configurations for the device's 16x32x8 matrices, after Prepare
	LinAlgTuning Tuning();

	// The wave size of the DXIL dot product kernels, after Prepare
	uint32_t DotWaveSize();

	// Whether AMD's driver extension answers for device, which spoofing the DXGI adapter doesn't change
	bool HasAmdExtension(ID3D12Device* device);

	// Around XeFG's init, which creates its pipelines on threads of its own and waits for them: the network port learns
	// them. The hook leaves the pipelines of every other XeFG context alone: another copy of the dll can share
	// libxess_fg and the device with this one, and has to see XeFG's own shaders to know them
	class Scope
	{
	public:
		Scope();
		~Scope();
		Scope(const Scope&) = delete;
		Scope& operator=(const Scope&) = delete;
	};

	// A Scope is alive on any thread
	bool InScope();
} // namespace WaveMatrix
