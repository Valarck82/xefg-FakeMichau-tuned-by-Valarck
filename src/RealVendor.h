#pragma once

#include <d3d12.h>

#include <cstdint>

// What GPU a device really is on, whatever adapter spoofers make DXGI say (OptiScaler's, so that games offer DLSS: an AMD
// or Intel GPU then reads as NVIDIA, and AMD's driver extension can be faked on any GPU).
//
// libxess_fg goes by the DXGI adapter's VendorId: 0x1002 gets AMD's set of flow network shaders, any other a slower
// generic one, and only 0x8086 gets Intel's driver extension with the XMX network. It finds the extension's dll in the
// driver folder of the display device with the adapter's VendorId and DeviceId. While a Scope is alive on a thread, the
// descriptions of the device's adapter that libxess_fg and Intel's extension read on it say what an AMD or Intel GPU
// is. The game and OptiScaler see what they saw before.
// DLSSG_TO_XEFG_REAL_VENDOR=0 turns that off for good
namespace RealVendor
{
	constexpr uint32_t Amd = 0x1002;
	constexpr uint32_t Intel = 0x8086;

	// The GPU's PCI vendor << 16 | device: from the Vulkan device behind D3D12OnVk or vkd3d-proton, else from the
	// kernel-mode driver. Where neither says, AMD without a device id if AMD's driver extension answers, else 0.
	// DLSSG_TO_XEFG_PCI=8086:9A49 says so instead, for development
	uint32_t PciIds(ID3D12Device* device);
	inline uint32_t VendorId(ID3D12Device* device) { return PciIds(device) >> 16; }

	// The same as the adapter's kernel-mode driver reports it, 0 where it doesn't: below DXGI, whose adapter descriptions
	// spoofers change
	uint32_t KernelPciIds(LUID luid);

	// The vendor of a Vulkan device by its driver (a VkDriverId), which goes by what the GPU is: the vendorID can be another's. Mesa can be
	// told to report one (force_vk_vendor), and Proton's WINE_HIDE_AMD_GPU, which D4R sets too, makes an AMD GPU's 10DE:2487.
	// reported, that vendorID, for any other driver
	uint32_t VulkanVendor(uint32_t driver, uint32_t reported);

	// Around everything that creates or inits an XeFG context, on the creating thread. Installs the adapter hooks on
	// first use
	class Scope
	{
	public:
		explicit Scope(ID3D12Device* device);
		~Scope();
		Scope(const Scope&) = delete;
		Scope& operator=(const Scope&) = delete;

	private:
		bool active = false;
		uint32_t previousIds = 0;
		LUID previousLuid{};
	};
} // namespace RealVendor
