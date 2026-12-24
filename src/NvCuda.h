#pragma once

#include <d3d12.h>
#include <wrl/client.h>

#include <cstdint>
#include <span>

// CUDA kernels in a D3D12 command list on NVIDIA GPUs, the way NVIDIA's DLSS runs its own: NVAPI's "cubin compute
// shader" calls (NvAPI_D3D12_CreateCubinComputeShaderEx, NvAPI_D3D12_LaunchCubinShader), which take a module built
// with NVIDIA's CUDA tools and record a launch of one of its kernels like a Dispatch. No CUDA context, no interop,
// any driver that runs DLSS. The kernels reach buffers by their GPU virtual addresses, passed as arguments.
//
// The calls are in NVIDIA's public nvapi.h under "Experimental API for internal use. DO NOT USE!", so nothing here
// trusts them: they're resolved by id from nvapi64.dll, every call is guarded against a fault in the driver, and the
// network port runs a kernel with a known answer before it uses any (NetworkPort.cpp).
//
// On a D3D12OnVk device NVAPI means nothing: there the same modules go through NVIDIA's Vulkan extension for it,
// VK_NVX_binary_import, the way vkd3d-proton implements NVAPI's calls (D3D12OnVk::CreateCudaKernel and
// LaunchCudaKernel), and buffers are reached by their Vulkan device addresses.
//
// The kernels are shaders/PortCuda.cu's, as modules in shaders/PortCuda.h: the network port's 3x3 convolutions on the
// tensor cores' int8 matrix multiply. Where they're supported they are what Auto runs (FrameGenerator.cpp
// PickWaveMatrix); DLSSG_TO_XEFG_CUDA=0 turns them off for good
namespace NvCuda
{
	// Whether device is of an NVIDIA GPU with tensor cores (RTX 20 and later, not the GTX 16 chips) whose driver has
	// the calls. pciDevice: its adapter's PCI device id, 0 if unknown. Checked for the first device asked about, the
	// answer stays. A D3D12OnVk device answers for itself, by what D3D12OnVk::CudaKernels found of it
	bool Supported(ID3D12Device* device, uint32_t pciDevice);

	// The address a kernel reaches buffer at, for its arguments: GetGPUVirtualAddress, on a D3D12OnVk device the
	// buffer's Vulkan device address (the one it gives out as GetGPUVirtualAddress is only for its root descriptors).
	// 0 if there is none
	uint64_t Address(ID3D12Resource* buffer);

	// A kernel created on a device, destroyed with this
	class Kernel
	{
	public:
		Kernel() = default;
		Kernel(Kernel&& other) noexcept;
		Kernel& operator=(Kernel&& other) noexcept;
		~Kernel();
		explicit operator bool() const { return handle != nullptr; }

	private:
		friend Kernel Create(ID3D12Device*, const char*, uint32_t);
		friend bool Launch(ID3D12GraphicsCommandList*, const Kernel&, uint32_t, uint32_t, std::span<const uint64_t>);
		Microsoft::WRL::ComPtr<ID3D12Device> device;
		void* handle = nullptr;
	};

	// The kernel name of shaders/PortCuda.cu (an extern "C" entry point) with blocks of threads threads. Empty if the
	// driver doesn't take it. Takes a few tenths of a millisecond; the first one of a process much longer
	Kernel Create(ID3D12Device* device, const char* name, uint32_t threads);

	// Records a launch of gridX x gridY blocks of kernel into list. arguments: the kernel's, all 64 bits wide; they
	// are copied. What the kernel reads has to be written and what it writes read behind UAV barriers, as with a
	// Dispatch. False if the driver refused it
	bool Launch(ID3D12GraphicsCommandList* list, const Kernel& kernel, uint32_t gridX, uint32_t gridY,
		std::span<const uint64_t> arguments);
} // namespace NvCuda
