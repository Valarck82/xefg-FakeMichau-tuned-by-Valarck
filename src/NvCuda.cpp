#include "NvCuda.h"

#include "D3D12OnVk.h"
#include "Log.h"
#include "shaders/PortCuda.h"

#include <atomic>
#include <cstring>
#include <string>
#include <string_view>
#include <type_traits>

namespace
{
	// NVAPI, declared by hand from NVIDIA's nvapi.h (MIT): status 0 is success
	using Status = int32_t;
	using Handle = void*;
	template <class... A> using Call = Status(__cdecl*)(A...);

	struct GraphicsCaps // NV_D3D12_GRAPHICS_CAPS_V1
	{
		uint32_t bits;
		uint16_t majorSm, minorSm;         // the architecture's internal version
		uint16_t majorCudaSm, minorCudaSm; // the compute capability CUDA documents (drivers of 2026 and later)
		uint32_t reserved[5];
	};

	struct ArchInfo // NV_GPU_ARCH_INFO_V2
	{
		uint32_t version;
		uint32_t architecture; // 0x160 Turing, 0x170 Ampere, 0x190 Ada, 0x1B0 Blackwell
		uint32_t implementation;
		uint32_t revision;
	};

	struct Api
	{
		Call<> initialize = nullptr;
		Call<Handle*, uint32_t*> enumPhysicalGpus = nullptr;
		Call<Handle, ArchInfo*> archInfo = nullptr;
		Call<IUnknown*, uint32_t, GraphicsCaps*> graphicsCapabilities = nullptr;
		Call<ID3D12Device*, const void*, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, const char*, Handle*> create = nullptr;
		Call<ID3D12GraphicsCommandList*, Handle, uint32_t, uint32_t, uint32_t, const void*, uint32_t> launch = nullptr;
		Call<ID3D12Device*, Handle> destroy = nullptr;
	};
	Api api;

	// Not NVAPI's: the call raised a structured exception
	constexpr Status Faulted = -100001;

	// function(arguments...) with a fault inside the driver caught
	template <class... A> Status Invoke(Call<A...> function, std::type_identity_t<A>... arguments)
	{
		__try
		{
			return function(arguments...);
		}
		__except (EXCEPTION_EXECUTE_HANDLER)
		{
			return Faulted;
		}
	}

	// The same for a call into NVIDIA's Vulkan driver, which D3D12OnVk makes: 0 if it came back
	template <class F> Status Guarded(const F& call)
	{
		__try
		{
			call();
			return 0;
		}
		__except (EXCEPTION_EXECUTE_HANDLER)
		{
			return Faulted;
		}
	}

	// Turing without tensor cores, where the matrix multiply runs but far slower than what it replaces: TU117
	// (GTX 1650, MX450 ..), TU116 (GTX 1650 SUPER to 1660 Ti), and the GTX cards on TU106, which aren't known to
	// have theirs enabled. pci: the GPU's PCI device id
	constexpr bool NoTensorCores(uint32_t pci)
	{
		return (pci >= 0x1F80 && pci <= 0x1FFF) || (pci >= 0x2180 && pci <= 0x21FF) || pci == 0x1F09 || pci == 0x1F0A ||
			pci == 0x1F0B;
	}

	// A kernel's end on either kind of device
	void Destroy(ID3D12Device* device, Handle handle)
	{
		if (!handle)
			return;
		if (D3D12OnVk::IsDevice(device))
			Guarded([=] { D3D12OnVk::DestroyCudaKernel(device, handle); });
		else
			Invoke(api.destroy, device, handle);
	}

	bool Load()
	{
		// The game's or the system's: with a real NVIDIA driver there is one. Stand-ins for other vendors' GPUs don't
		// have the calls
		HMODULE module = LoadLibraryW(L"nvapi64.dll");
		auto query = module ? reinterpret_cast<void* (__cdecl*)(uint32_t)>(GetProcAddress(module, "nvapi_QueryInterface"))
			: nullptr;
		if (!query)
		{
			Log::Info("CUDA kernels: no nvapi64.dll");
			return false;
		}

		const auto resolve = [query](auto& call, uint32_t id) { call = reinterpret_cast<std::remove_reference_t<decltype(call)>>(query(id)); };
		resolve(api.initialize, 0x0150E828);
		resolve(api.enumPhysicalGpus, 0xE5AC921F);
		resolve(api.archInfo, 0xD8265D24);
		resolve(api.graphicsCapabilities, 0x01E87354);
		resolve(api.create, 0x3151211B);  // NvAPI_D3D12_CreateCubinComputeShaderEx
		resolve(api.launch, 0x5C52BB86);  // NvAPI_D3D12_LaunchCubinShader
		resolve(api.destroy, 0x7FB785BA); // NvAPI_D3D12_DestroyCubinComputeShader
		if (!api.initialize || !api.create || !api.launch || !api.destroy)
		{
			Log::Info("CUDA kernels: this nvapi64.dll doesn't have the cubin calls");
			return false;
		}

		if (const Status status = Invoke(api.initialize))
		{
			Log::Info("CUDA kernels: NvAPI_Initialize failed ({})", status);
			return false;
		}
		return true;
	}

	// The GPU's CUDA compute capability as major * 10 + minor (75 Turing, 86 Ampere, 89 Ada, 120 Blackwell), 0 if the
	// device isn't NVIDIA's or the driver doesn't say
	uint32_t ComputeCapability(ID3D12Device* device, Handle gpu)
	{
		GraphicsCaps caps{};
		// The structure's version: its size and 1
		if (!api.graphicsCapabilities || Invoke(api.graphicsCapabilities, device, uint32_t(sizeof(caps)) | 1u << 16, &caps))
			return 0;
		if (caps.majorCudaSm)
			return caps.majorCudaSm * 10u + caps.minorCudaSm;
		// Drivers before those fields have the internal version, which was CUDA's up to Ada (Blackwell: 10.x)
		if (caps.majorSm >= 7)
			return caps.majorSm >= 10 ? 120 : caps.majorSm * 10u + caps.minorSm;

		// or only the architecture
		ArchInfo arch{ sizeof(ArchInfo) | 2 << 16 };
		if (!gpu || !api.archInfo || Invoke(api.archInfo, gpu, &arch))
			return 0;
		return arch.architecture >= 0x1B0 ? 120 : arch.architecture >= 0x190 ? 89 : arch.architecture >= 0x170 ? 86
			: arch.architecture >= 0x160 ? 75 : 0;
	}
} // namespace

bool NvCuda::Supported(ID3D12Device* device, uint32_t pciDevice)
{
	static const bool off = []
		{
			char setting[8]{};
			if (!GetEnvironmentVariableA("DLSSG_TO_XEFG_CUDA", setting, sizeof(setting)) || setting[0] != '0')
				return false;
			Log::Info("CUDA kernels: off (DLSSG_TO_XEFG_CUDA=0)");
			return true;
		}();
	if (off)
		return false;

	// No NVAPI there. Which architecture's kernels the driver picks the self-test tells, as everywhere
	if (D3D12OnVk::IsDevice(device))
	{
		const uint32_t pci = D3D12OnVk::PciIds(device) & 0xFFFF;
		const bool kernels = D3D12OnVk::CudaKernels(device), ok = kernels && !NoTensorCores(pci);
		static std::atomic<ID3D12Device*> said = nullptr;
		if (said.exchange(device) != device)
			Log::Info("CUDA kernels: {} (PCI device {:04X}{})", ok ? "available on this Vulkan device" : kernels
				? "not for this GPU" : "not on this Vulkan device", pci, kernels && !ok ? ", no tensor cores" : "");
		return ok;
	}

	static const bool supported = [device, pci = pciDevice]
		{
			// First, NVAPI isn't needed for it
			if (NoTensorCores(pci))
			{
				Log::Info("CUDA kernels: not for this GPU (PCI device {:04X}, no tensor cores)", pci);
				return false;
			}
			if (!Load())
				return false;

			// For the architecture where the driver doesn't say the capability: the first GPU's, with several a guess
			Handle gpus[64]{};
			uint32_t count = 0;
			if (!api.enumPhysicalGpus || Invoke(api.enumPhysicalGpus, gpus, &count) || !count)
				gpus[0] = nullptr;

			// A stand-in nvapi64.dll for another vendor's GPU fails this query, before anything it would make up
			const uint32_t capability = ComputeCapability(device, gpus[0]);
			const bool ok = capability >= 75;
			Log::Info("CUDA kernels: {} (compute capability {}.{}, PCI device {:04X})", ok ? "available" : "not for this GPU",
				capability / 10, capability % 10, pci);
			return ok;
		}();
	return supported;
}

uint64_t NvCuda::Address(ID3D12Resource* buffer)
{
	return D3D12OnVk::IsResource(buffer) ? D3D12OnVk::KernelAddress(buffer) : buffer->GetGPUVirtualAddress();
}

NvCuda::Kernel::Kernel(Kernel&& other) noexcept : device(std::move(other.device)), handle(other.handle)
{
	other.handle = nullptr;
}

NvCuda::Kernel& NvCuda::Kernel::operator=(Kernel&& other) noexcept
{
	if (this != &other)
	{
		Destroy(device.Get(), handle);
		device = std::move(other.device);
		handle = other.handle;
		other.handle = nullptr;
	}
	return *this;
}

NvCuda::Kernel::~Kernel()
{
	Destroy(device.Get(), handle);
}

NvCuda::Kernel NvCuda::Create(ID3D12Device* device, const char* name, uint32_t threads)
{
	// A conv kernel has a module of its own, the others share "util"
	const auto find = [](std::string_view wanted) -> const PortCudaModule*
		{
			for (const auto& m : PortCudaModules)
				if (wanted == m.name)
					return &m;
			return nullptr;
		};
	const PortCudaModule* module = find(name);
	if (!module)
		module = find("util");

	Kernel kernel;
	if (module && D3D12OnVk::IsDevice(device))
	{
		// The same module and name through VK_NVX_binary_import, D3D12OnVk logs what the driver says to it
		Handle created = nullptr;
		if (Guarded([&] { created = D3D12OnVk::CreateCudaKernel(device, module->fatbin, module->size, name, threads); }))
			Log::Warn("CUDA kernels: creating {} failed (the driver faulted)", name);
		if (created)
		{
			kernel.device = device;
			kernel.handle = created;
		}
		return kernel;
	}

	if (!module || !api.create)
		return kernel;

	Handle handle = nullptr;
	const Status status = Invoke(api.create, device, module->fatbin, static_cast<uint32_t>(module->size), threads, 1u, 1u, 0u,
		name, &handle);
	if (status || !handle)
	{
		Log::Warn("CUDA kernels: creating {} failed ({})", name, status == Faulted ? "the driver faulted"
			: std::to_string(status));
		return kernel;
	}

	kernel.device = device;
	kernel.handle = handle;
	return kernel;
}

bool NvCuda::Launch(ID3D12GraphicsCommandList* list, const Kernel& kernel, uint32_t gridX, uint32_t gridY,
	std::span<const uint64_t> arguments)
{
	if (!kernel.handle || !gridX || !gridY)
		return false;
	if (D3D12OnVk::IsDevice(kernel.device.Get()))
		return Guarded([&] { D3D12OnVk::LaunchCudaKernel(list, kernel.handle, gridX, gridY, arguments); }) == 0;
	return Invoke(api.launch, list, kernel.handle, gridX, gridY, 1u, arguments.data(),
		static_cast<uint32_t>(arguments.size_bytes())) == 0;
}
