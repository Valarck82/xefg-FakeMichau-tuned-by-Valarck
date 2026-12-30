// A D3D12 device on top of a Vulkan device, with just enough of D3D12 for XeFG, FrameGenerator and the network port:
// compute work, copies, timestamps and the resources they use. Compute shaders are translated from DXIL to SPIR-V with
// dxil-spirv, linked in statically.
//
// Our own images always stay in VK_IMAGE_LAYOUT_GENERAL and every barrier is a full memory barrier. Wrapped images
// take the layouts matching the D3D12 states their barriers name.
//
// Nothing is submitted to the game's queues: every command list records into the wrapped command buffer of the
// evaluation in progress, queues and fences complete right away.
#pragma once

#include "Vk.h"

#include <d3d12.h>

#include <filesystem>
#include <functional>
#include <span>

namespace D3D12OnVk
{
	struct DeviceInfo
	{
		PFN_vkGetInstanceProcAddr getInstanceProcAddr = nullptr;
		PFN_vkGetDeviceProcAddr getDeviceProcAddr = nullptr; // optional
		VkInstance instance = VK_NULL_HANDLE;
		VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
		VkDevice device = VK_NULL_HANDLE;
		// The device enabled VK_KHR_maintenance8, whose copies go between depth and color images
		bool depthColorCopies = false;
		// The device enabled shaderFloat16
		bool halfFloats = false;
		// Whether the device enabled what CUDA kernels need, VK_NVX_binary_import and bufferDeviceAddress (CudaKernels):
		// vkd3d-proton tells what its device enabled, a game's device can't be asked
		enum class Enabled { Unknown, No, Yes };
		Enabled cudaKernels = Enabled::Unknown;
		// It's the device behind vkd3d-proton's D3D12, not a Vulkan game's own
		bool vkd3d = false;
	};

	// nullptr on failure, the log says why
	ID3D12Device* CreateDevice(const DeviceInfo& info);

	// A command list recording into commandBuffer, which must be in the recording state. It can't be closed or reset.
	// Command lists the device creates record into it too while it's alive
	ID3D12GraphicsCommandList* WrapCommandBuffer(ID3D12Device* device, VkCommandBuffer commandBuffer);

	bool IsDevice(ID3D12Device* device);
	// and it's over vkd3d-proton's Vulkan device, not a Vulkan game's
	bool OnVkd3d(ID3D12Device* device);

	// Shaders can take 16-bit floats: the device is known to have enabled them, or is RADV's, which compiles SPIR-V by
	// what the GPU can do
	bool HalfFloats(ID3D12Device* device);

	// The PCI vendor of the device's GPU, by its driver (RealVendor::VulkanVendor)
	uint32_t VendorId(ID3D12Device* device);
	// The same vendor << 16 | the PCI device
	uint32_t PciIds(ID3D12Device* device);

	// The device takes compute shaders as SPIR-V too, for the dll's own kernels: binding N of set 0 is root parameter N
	// of the pipeline's root signature, push constants its root constants, subgroups are of the kernel's
	// NetworkPort::SubgroupSize. Whether those can use int8 16x16x16 cooperative matrices (VK_KHR_cooperative_matrix)
	// and their element coordinates (VK_EXT_cooperative_matrix_maintenance1). DLSSG_TO_XEFG_COOPERATIVE_MATRIX=0 says no
	bool CooperativeMatrices(ID3D12Device* device);

	// Whether the network port's int8 dot product kernels run on the device: packed 4x8-bit signed dot products the GPU
	// accelerates (VK_KHR_shader_integer_dot_product) and compute subgroups of DotSubgroupSize. Preferred: they are
	// what the port runs unless told otherwise, on RDNA2 (GFX10.3), where they were made for; other GPUs only
	// run them when picked. DLSSG_TO_XEFG_DOT=1 prefers them wherever they run, over cooperative matrices and CUDA kernels too, =0 says
	// they don't
	// Fallback on GFX11+ comes after matrix kernels in Auto, only on RADV: with AMD's Windows driver nobody has timed them there
	enum class DotProducts { None, Usable, Preferred, Fallback };
	DotProducts IntegerDotProducts(ID3D12Device* device);

	// The subgroup size of the dot product kernels the port runs on the device: 64 on AMD's GFX11 on (RDNA3, RDNA4:
	// faster there), 32 on the others, among them the older AMD ones that run wave64 in two passes.
	// DLSSG_TO_XEFG_DOT_WAVE=32 or 64 picks one, as far as the GPU has it
	uint32_t DotSubgroupSize(ID3D12Device* device);
	// AMD's own Vulkan driver, on Windows or AMDVLK: its compiler (LLPC) needs dot product kernels of their own
	// (shaders/PortDotLlpc.h), all for subgroups of 32 whatever DLSSG_TO_XEFG_DOT_WAVE says. By FakeMichau (his build 37, 5ce0216)
	bool Llpc(ID3D12Device* device);
	// Vulkan DP4a on RADV RDNA 2 only, independent of a forced preference for dot products.
	bool Rdna2Aco(ID3D12Device* device);

	// Kernels with 16-bit integers (shaderInt16) may run on the device: three layers of TunedNetworks.h and three of TunedUNetProducts.h.
	// Only on vkd3d-proton's device and on RADV, on others the game may not have enabled them
	bool ShortIntegers(ID3D12Device* device);

	// The device can run this fork's warp, splat and composition (TunedOptical.inl, TunedWarp.inl, TunedSplat.inl)
	bool OwnPasses(ID3D12Device* device);

	struct DotSupport
	{
		DotProducts dots = DotProducts::None;
		uint32_t subgroupSize = 32;
		bool radvRdna2 = false;
	};

	// IntegerDotProducts and DotSubgroupSize by what the GPU of physicalDevice has, whatever a device of it enabled. Also
	// for the DXIL dot product kernels on vkd3d-proton's D3D12, through the Vulkan device behind it
	DotSupport GpuDotProducts(PFN_vkGetInstanceProcAddr getInstanceProcAddr, VkInstance instance,
		VkPhysicalDevice physicalDevice);

	// DLSSG_TO_XEFG_DOT and DLSSG_TO_XEFG_DOT_WAVE applied to a GPU's dot products, which run (usable) with subgroups of
	// minSize to maxSize: Preferred on RDNA2 (rdna2) and with DOT=1, None with DOT=0; subgroups of DOT_WAVE, else size,
	// as far as the GPU has them
	DotSupport DotSettings(bool usable, bool rdna2, uint32_t size, uint32_t minSize, uint32_t maxSize);

	// CUDA kernels can be created on the device and launched in its command buffers, as NVAPI's cubin calls do on
	// D3D12 (NvCuda.h), through VK_NVX_binary_import: the GPU is NVIDIA's, lists the extension and has
	// bufferDeviceAddress, and the device enabled both. Enabled: what DeviceInfo::cudaKernels says; where that is
	// Unknown, that the device resolves the commands (vkGetDeviceProcAddr has none of an extension that isn't
	// enabled), which is all Vulkan tells about a device someone else created
	bool CudaKernels(ID3D12Device* device);

	// The kernel name of module, a fatbin as NVAPI takes it, with blocks of threads threads. Null if the driver doesn't
	// take it, the log says why. Destroyed with DestroyCudaKernel, before the device is
	void* CreateCudaKernel(ID3D12Device* device, const void* module, size_t size, const char* name, uint32_t threads);
	void DestroyCudaKernel(ID3D12Device* device, void* kernel);

	// Records a launch of gridX x gridY blocks of kernel into list, between two full memory barriers: all that was
	// recorded before it is done and visible to it, what it writes is to all that comes after it. arguments: the
	// kernel's, 64 bits each, handed to the driver while this records. Among the passes of the U-Net while a warp waits
	// for its composition (OpticalUNet) it's recorded with them, from a copy of its arguments
	void LaunchCudaKernel(ID3D12GraphicsCommandList* list, void* kernel, uint32_t gridX, uint32_t gridY,
		std::span<const uint64_t> arguments);

	bool IsResource(ID3D12Resource* resource);

	// The address a CUDA kernel reaches buffer at (VK_KHR_buffer_device_address), on a device with CudaKernels; 0 if
	// there is none. GetGPUVirtualAddress is another one, made up for this layer's root descriptors
	uint64_t KernelAddress(ID3D12Resource* buffer);

	// Releases what the device kept alive for command buffers the GPU may still run, once it's idle
	void ReleaseHeld(ID3D12Device* device);

	// Optional MFG path on a wrapped list. The caller has already checked IsDevice.
	bool SameImage(ID3D12Resource* a, ID3D12Resource* b);
	bool PrepareCapture(ID3D12Resource* source, ID3D12Resource* output);
	bool CaptureViewsReady(D3D12_CPU_DESCRIPTOR_HANDLE first);
	void BeginMfgOutput(ID3D12GraphicsCommandList* list, ID3D12Resource* slot, ID3D12Resource* output);
	bool EndMfgOutput(ID3D12GraphicsCommandList* list);

	// A 2D image the caller owns. Its layout is whatever the D3D12 state of the first barrier on it says
	ID3D12Resource* WrapImage(ID3D12Device* device, VkImage image, VkFormat format, uint32_t width, uint32_t height,
		bool unorderedAccess);

	// A 2D image of another owner of the Vulkan device who tracks it in D3D12 states, with layouts of its own for them
	// (vkd3d-proton). desc: the owner's description of it. layout: the layout the owner has it in, in a state. The
	// first barrier on it takes it from there, RestoreLayouts gives it back
	ID3D12Resource* WrapImage(ID3D12Device* device, VkImage image, VkFormat format, const D3D12_RESOURCE_DESC& desc,
		std::function<VkImageLayout(D3D12_RESOURCE_STATES)> layout);

	// Returns every image wrapped with a layout function to its owner's layout of the state its barriers left it in.
	// Recorded into list, a wrapped command buffer's
	void RestoreLayouts(ID3D12GraphicsCommandList* list);

	// Optical warp in composition. Only the port's known U-Net kernels may run between a matched warp and composition.
	bool OpticalUNet(ID3D12GraphicsCommandList* list);
	void FinishOptical(ID3D12GraphicsCommandList* list);

	// Around XeFG's evaluation, on a wrapped list: barriers wait for the first pass that needs them (TunedWaits.h). Turning it off
	// records the one still left for later. The caller has already checked IsDevice.
	void SkipWaits(ID3D12GraphicsCommandList* list, bool on);

	// Sharper motion: whether list's next dispatch, of XeFG's composition, will be the dll's own one that keeps the detail of moving
	// textures (TunedSharpQuads.comp). False: it has to run as a pass of its own (NetworkPort's RecordBlend), as always in Vulkan games
	// but on RADV. uiMode, debug: XeFG's constants 14 and 15 for it
	bool SharpComposition(ID3D12GraphicsCommandList* list, ID3D12PipelineState* composition, uint32_t uiMode, bool debug);

	// Whether that's never so on device, but always FakeMichau's own passes (MichauVulkan.inl)
	bool SharpAlone(ID3D12Device* device);

	// Faster splat with FakeMichau's motion map, on a wrapped list just before the map's dispatch. splat: the view that the map reads, of width x
	// height cells. True: this fork's splat by columns is there (TunedSplat.inl), and the dispatch has to be the map that knows it. able: that
	// one can run. False: XeFG's is there, also if it had to be put back, and the next ones can be by columns if able
	bool ColumnsForMap(ID3D12GraphicsCommandList* list, D3D12_GPU_DESCRIPTOR_HANDLE splat, uint32_t width, uint32_t height, bool able);

	// Whether that map can take the next frame's splat by columns, by the last evaluation
	bool ColumnsReady(ID3D12Device* device);

	// Around XeFG's evaluation, on a wrapped list: the size of the grid its motion vectors are splatted to, their own, and 0 after it.
	// columnSplat: the splat with half the writes (TunedSplat.inl). The caller has already checked IsDevice.
	void MotionGrid(ID3D12GraphicsCommandList* list, uint32_t width, uint32_t height, bool columnSplat);

	// The format of the output of the XeFG context about to be created on device: it creates its warps and compositions for all of them,
	// and only those for this one get the dll's own variants
	void ExpectOutput(ID3D12Device* device, DXGI_FORMAT format);

	// Cleaner UI, around XeFG's evaluation, on a wrapped list: the pair of real frames it's for, one more than the pair before's, 0 for
	// off and after it. older, newer: the two frames without interface, of the output's size, null if the game doesn't give both. The
	// caller has already checked IsDevice.
	void CleanUi(ID3D12GraphicsCommandList* list, uint64_t pair, ID3D12Resource* older = nullptr, ID3D12Resource* newer = nullptr);

	// Debug's "Measure and save frames" (TunedCapture.inl): before each evaluation, what of it goes to files in
	// folder. number: the shot, from 1, 0 for nothing. frame: real frames since the shot's first. all: more than what the
	// warp reads. A shot is written once the GPU is surely done with it, until then it's pending
	struct Shot
	{
		uint32_t number = 0, frame = 0;
		bool all = false;
	};
	void Capture(const Shot& shot, uint32_t slot, uint32_t slots, const std::filesystem::path& folder);
	bool CapturePending();
} // namespace D3D12OnVk
