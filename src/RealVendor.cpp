#include "RealVendor.h"
#include "D3D12OnVk.h"
#include "Log.h"
#include "Util.h"
#include "Vkd3d.h"
#include "WaveMatrix.h"
#include "XeFG.h"

#include <Windows.h>
#include <dxgi1_6.h>
#include <intrin.h>
#include <wrl/client.h>

#include <array>
#include <atomic>
#include <cstdio>
#include <mutex>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace
{
	// vtable slots: IDXGIAdapter::GetDesc 8, IDXGIAdapter1::GetDesc1 10, IDXGIAdapter2::GetDesc2 11,
	// IDXGIAdapter4::GetDesc3 16
	enum Slot : size_t { GetDesc = 8, GetDesc1 = 10, GetDesc2 = 11, GetDesc3 = 16 };

	// What a patched vtable slot held before. Entries are only ever added, readers need no lock
	struct Original
	{
		void** vtable;
		size_t slot;
		void* function;
	};

	std::array<Original, 64> originals;
	std::atomic<size_t> originalCount = 0;
	std::mutex installMutex;
	// What the thread's Scope shows, vendor << 16 | device, for the adapter with this LUID. 0: no Scope
	thread_local uint32_t scopeIds = 0;
	thread_local LUID scopeLuid{};
	const bool disabled = [] {
		char setting[8]{};
		return GetEnvironmentVariableA("DLSSG_TO_XEFG_REAL_VENDOR", setting, sizeof(setting)) && setting[0] == '0';
	}();

	void* OriginalOf(void* adapter, size_t slot)
	{
		auto vtable = *reinterpret_cast<void***>(adapter);
		for (size_t i = 0, n = originalCount; i < n; i++)
		{
			if (originals[i].vtable == vtable && originals[i].slot == slot)
				return originals[i].function;
		}

		return nullptr;
	}

	// libxess_fg asks on the thread that creates its context, as observed, and so does Intel's extension below its calls:
	// that looks for the first adapter with Intel's VendorId, for its name. The game's and OptiScaler's calls, on that
	// thread or others, and XeFG contexts on other devices pass through
	__declspec(noinline) bool ForXeFG(void* returnAddress)
	{
		if (scopeIds == 0)
			return false;

		return CalledFrom(GetModuleHandleW(XeFG::Library().path.c_str()), returnAddress) ||
			CalledFrom(GetModuleHandleW(L"igdext64.dll"), returnAddress);
	}

	template <class Desc, class Adapter>
	__declspec(noinline) HRESULT DescribeForXeFG(HRESULT(STDMETHODCALLTYPE* original)(Adapter*, Desc*), Adapter* self,
		Desc* desc)
	{
		HRESULT hr = original(self, desc);

		// Another GPU of the machine stays what it is
		if (SUCCEEDED(hr) && desc->AdapterLuid.LowPart == scopeLuid.LowPart && desc->AdapterLuid.HighPart == scopeLuid.HighPart)
		{
			desc->VendorId = scopeIds >> 16;

			// AMD's stays as DXGI has it, XeFG only looks a driver up by it for Intel
			if (desc->VendorId == RealVendor::Intel && (scopeIds & 0xFFFF))
				desc->DeviceId = scopeIds & 0xFFFF;
		}

		return hr;
	}

	// Only tail calls the original for everyone else's calls, so hooks behind it see their caller's return address and
	// no frame of the dll's
	template <class Desc, class Adapter, size_t SlotIndex>
	HRESULT STDMETHODCALLTYPE Describe(Adapter* self, Desc* desc)
	{
		auto original = reinterpret_cast<HRESULT(STDMETHODCALLTYPE*)(Adapter*, Desc*)>(OriginalOf(self, SlotIndex));

		if (desc && ForXeFG(_ReturnAddress()))
			return DescribeForXeFG(original, self, desc);

		return original(self, desc);
	}

	// Hooks the method behind interface pointer object, once per vtable
	template <class Interface, class Desc, size_t SlotIndex>
	void Patch(IUnknown* adapter)
	{
		ComPtr<Interface> object;
		if (FAILED(adapter->QueryInterface(IID_PPV_ARGS(&object))))
			return;

		auto vtable = *reinterpret_cast<void***>(object.Get());
		if (OriginalOf(object.Get(), SlotIndex) || originalCount >= originals.size())
			return;

		auto hook = reinterpret_cast<void*>(&Describe<Desc, Interface, SlotIndex>);
		if (vtable[SlotIndex] == hook)
			return;

		PinThisModule();
		originals[originalCount] = { vtable, SlotIndex, vtable[SlotIndex] };
		originalCount++;

		DWORD protection;
		VirtualProtect(&vtable[SlotIndex], sizeof(void*), PAGE_READWRITE, &protection);
		vtable[SlotIndex] = hook;
		VirtualProtect(&vtable[SlotIndex], sizeof(void*), protection, &protection);
	}

	void PatchAdapter(IUnknown* adapter)
	{
		Patch<IDXGIAdapter, DXGI_ADAPTER_DESC, GetDesc>(adapter);
		Patch<IDXGIAdapter1, DXGI_ADAPTER_DESC1, GetDesc1>(adapter);
		Patch<IDXGIAdapter2, DXGI_ADAPTER_DESC2, GetDesc2>(adapter);
		Patch<IDXGIAdapter4, DXGI_ADAPTER_DESC3, GetDesc3>(adapter);
	}

	// The adapter objects a caller gets from the device's LUID and from plain enumeration, as XeFG would
	void Install(ID3D12Device* device)
	{
		std::lock_guard lock(installMutex);
		ComPtr<IDXGIFactory1> factory;

		if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))))
			return;

		ComPtr<IDXGIFactory4> factory4;
		ComPtr<IDXGIAdapter1> adapter;

		if (SUCCEEDED(factory.As(&factory4)) &&
			SUCCEEDED(factory4->EnumAdapterByLuid(device->GetAdapterLuid(), IID_PPV_ARGS(&adapter))))
			PatchAdapter(adapter.Get());

		adapter.Reset();
		for (UINT i = 0; factory->EnumAdapters1(i, &adapter) == S_OK; i++, adapter.Reset())
			PatchAdapter(adapter.Get());

		ComPtr<IDXGIFactory6> factory6;
		if (SUCCEEDED(factory.As(&factory6)))
		{
			adapter.Reset();
			for (UINT i = 0; factory6->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_UNSPECIFIED,
				IID_PPV_ARGS(&adapter)) == S_OK; i++, adapter.Reset())
				PatchAdapter(adapter.Get());
		}
	}

	// gdi32's D3DKMT functions and their structures for an adapter's PCI ids (d3dkmthk.h)
	struct KmtOpenAdapterFromLuid { LUID luid; UINT adapter; };
	struct KmtQueryAdapterInfo { UINT adapter; UINT type; void* data; UINT size; };
	struct KmtQueryDeviceIds { UINT physicalAdapterIndex, vendorId, deviceId, subVendorId, subSystemId, revisionId, busType; };
	struct KmtCloseAdapter { UINT adapter; };
	constexpr UINT KmtPhysicalAdapterDeviceIds = 31; // KMTQAITYPE_PHYSICALADAPTERDEVICEIDS

	uint32_t VulkanPciIds(ID3D12DXVKInteropDevice* interop)
	{
		VkInstance instance = VK_NULL_HANDLE;
		VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
		VkDevice vulkanDevice = VK_NULL_HANDLE;
		const auto getInstanceProcAddr = Vkd3dGetInstanceProcAddr();
		if (!getInstanceProcAddr || FAILED(interop->GetVulkanHandles(&instance, &physicalDevice, &vulkanDevice)))
			return 0;

		const auto getProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
			getInstanceProcAddr(instance, "vkGetPhysicalDeviceProperties2"));
		if (!getProperties)
			return 0;

		VkPhysicalDeviceDriverProperties driver{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES };
		VkPhysicalDeviceProperties2 properties{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &driver };
		getProperties(physicalDevice, &properties);

		return RealVendor::VulkanVendor(driver.driverID, properties.properties.vendorID) << 16 | (properties.properties.deviceID & 0xFFFF);
	}

	uint32_t FindPciIds(ID3D12Device* device)
	{
		char setting[16]{};
		unsigned vendor = 0, id = 0;
		if (GetEnvironmentVariableA("DLSSG_TO_XEFG_PCI", setting, sizeof(setting)) &&
			sscanf_s(setting, "%4x:%4x", &vendor, &id) == 2)
			return vendor << 16 | id;

		uint32_t ids = 0;
		if (ComPtr<ID3D12DXVKInteropDevice> interop; D3D12OnVk::IsDevice(device))
			ids = D3D12OnVk::PciIds(device);
		else if (SUCCEEDED(device->QueryInterface(IID_PPV_ARGS(&interop))))
			ids = VulkanPciIds(interop.Get());

		if (!ids && !D3D12OnVk::IsDevice(device))
			ids = RealVendor::KernelPciIds(device->GetAdapterLuid());

		// Last: OptiScaler can answer for the extension on any GPU
		if (!ids && !D3D12OnVk::IsDevice(device) && WaveMatrix::HasAmdExtension(device))
			ids = RealVendor::Amd << 16;

		return ids;
	}

	// Once: what the GPU is, what DXGI says it is, what XeFG gets to see
	void LogAdapter(ID3D12Device* device, uint32_t ids, bool shown)
	{
		static std::once_flag logged;
		std::call_once(logged, [&]
			{
				ComPtr<IDXGIFactory4> factory;
				ComPtr<IDXGIAdapter1> adapter;
				DXGI_ADAPTER_DESC1 desc{};

				if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) &&
					SUCCEEDED(factory->EnumAdapterByLuid(device->GetAdapterLuid(), IID_PPV_ARGS(&adapter))))
					adapter->GetDesc1(&desc);

				const uint32_t vendor = shown ? ids >> 16 : desc.VendorId;
				const uint32_t id = shown && vendor == RealVendor::Intel && (ids & 0xFFFF) ? ids & 0xFFFF : desc.DeviceId;
				Log::Info("GPU: PCI {:04X}:{:04X}, DXGI says {:04X}:{:04X}, XeFG is shown {:04X}:{:04X}{}", ids >> 16,
					ids & 0xFFFF, desc.VendorId, desc.DeviceId, vendor, id, disabled ? " (DLSSG_TO_XEFG_REAL_VENDOR=0)" : "");
			});
	}
} // namespace

uint32_t RealVendor::VulkanVendor(uint32_t driver, uint32_t reported)
{
	switch (driver)
	{
	case VK_DRIVER_ID_MESA_RADV:
	case VK_DRIVER_ID_AMD_PROPRIETARY:
	case VK_DRIVER_ID_AMD_OPEN_SOURCE:
		return Amd;
	case VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA:
	case VK_DRIVER_ID_INTEL_PROPRIETARY_WINDOWS:
		return Intel;
	default:
		return reported;
	}
}

uint32_t RealVendor::KernelPciIds(LUID luid)
{
	HMODULE gdi = LoadLibraryW(L"gdi32.dll");
	auto open = gdi ? reinterpret_cast<LONG(APIENTRY*)(KmtOpenAdapterFromLuid*)>(
		GetProcAddress(gdi, "D3DKMTOpenAdapterFromLuid")) : nullptr;
	auto query = gdi ? reinterpret_cast<LONG(APIENTRY*)(const KmtQueryAdapterInfo*)>(
		GetProcAddress(gdi, "D3DKMTQueryAdapterInfo")) : nullptr;
	auto close = gdi ? reinterpret_cast<LONG(APIENTRY*)(const KmtCloseAdapter*)>(
		GetProcAddress(gdi, "D3DKMTCloseAdapter")) : nullptr;
	KmtOpenAdapterFromLuid adapter{ luid };

	if (!open || !query || !close || open(&adapter) < 0)
		return 0;

	KmtQueryDeviceIds ids{};
	const KmtQueryAdapterInfo info{ adapter.adapter, KmtPhysicalAdapterDeviceIds, &ids, sizeof(ids) };
	const bool found = query(&info) >= 0;
	const KmtCloseAdapter closed{ adapter.adapter };
	close(&closed);
	return found ? ids.vendorId << 16 | (ids.deviceId & 0xFFFF) : 0;
}

uint32_t RealVendor::PciIds(ID3D12Device* device)
{
	// By adapter as well: a later device can have the address of an earlier one
	struct Known
	{
		ID3D12Device* device;
		LUID luid;
		uint32_t ids;
	};
	static std::mutex mutex;
	static std::vector<Known> known;

	if (!device)
		return 0;

	const LUID luid = device->GetAdapterLuid();
	std::scoped_lock lock(mutex);

	for (const Known& k : known)
	{
		if (k.device == device && k.luid.LowPart == luid.LowPart && k.luid.HighPart == luid.HighPart)
			return k.ids;
	}

	const uint32_t ids = FindPciIds(device);
	known.push_back({ device, luid, ids });
	return ids;
}

RealVendor::Scope::Scope(ID3D12Device* device)
{
	const uint32_t ids = PciIds(device);
	const bool shown = !disabled && (ids >> 16 == Amd || ids >> 16 == Intel);

	if (device)
		LogAdapter(device, ids, shown);

	if (!shown)
		return;

	Install(device);
	previousIds = scopeIds;
	previousLuid = scopeLuid;
	scopeIds = ids;
	scopeLuid = device->GetAdapterLuid();
	active = true;
}

RealVendor::Scope::~Scope()
{
	if (active)
	{
		scopeIds = previousIds;
		scopeLuid = previousLuid;
	}
}
