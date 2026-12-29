// The nvngx_dlssg exports. XeFG has no Vulkan API, on Vulkan it runs on D3D12OnVk, and so it does on vkd3d-proton
// where that gets it the network port's cooperative matrix or int8 dot product kernels
#include "D3D12OnVk.h"
#include "FrameGenerator.h"
#include "Log.h"
#include "NetworkPort.h"
#include "NvCuda.h"
#include "Plugin.h"
#include "Util.h"
#include "Vkd3d.h"

#include <dxgi.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#define NGX_EXPORT extern "C" __declspec(dllexport)

// The handle given out is ours, the caller hands it back untouched
struct FeatureHandle : NGXHandle
{
	std::shared_ptr<FrameGenerator> generator;

	// vkd3d-proton's device where the generator can run on a D3D12OnVk device over its Vulkan device (see
	// OnVkd3dVulkan), and whether it does
	ComPtr<ID3D12Device> device;
	ComPtr<ID3D12DXVKInteropDevice1> interop;
	bool onVulkan = false;

	// The generator that told OptiScaler the current set's later evaluations read none of the game's resources (see
	// CooperativeCapture), they read its copies
	const FrameGenerator* capturedBy = nullptr;
};

// valarck: the dll keeps what it holds of the GPU's memory once OptiScaler uses another frame generator, and may never hear of the game
// again. With no feature left, what D3D12 alone can give back goes after a while, when no frame can be using it: XeFG's contexts, which
// that other one may share the library with, wait for a call from the game (CreateFeature, Shutdown)
namespace Idle
{
	constexpr auto Wait = std::chrono::seconds(5);

	static std::mutex mutex;
	static uint32_t features = 0;
	static uint64_t changes = 0; // features created or released
	static std::chrono::steady_clock::time_point since;

	static void Created()
	{
		std::scoped_lock guard(mutex);
		if (!features && changes && std::chrono::steady_clock::now() - since >= Wait)
			DeferredDestroy::Collect(true);
		features++;
		changes++;
	}

	// Whether it was the last one
	static bool Released()
	{
		std::scoped_lock guard(mutex);
		changes++;
		if (features && --features)
			return false;
		since = std::chrono::steady_clock::now();
		PinThisModule(); // the thread runs its code
		try
		{
			std::thread([released = changes]
				{
					std::this_thread::sleep_for(Wait);
					std::scoped_lock guard(mutex);
					if (changes == released)
						NetworkPort::Trim();
				}).detach();
		}
		catch (const std::exception&) {} // Shutdown does it, or nothing
		return true;
	}

	static void Shutdown()
	{
		std::scoped_lock guard(mutex);
		if (!features)
			NetworkPort::Trim();
	}
} // namespace Idle

// The D3D12OnVk device the Vulkan exports' features run on, and the D3D12 ones' on vkd3d-proton: created by the
// first CreateFeature, over the game's Vulkan device or vkd3d-proton's
static D3D12OnVk::DeviceInfo vulkanInfo;
static ComPtr<ID3D12Device> vulkanDevice;
// vkd3d-proton's Vulkan device enabled what the port's dot product kernels need
static bool vkd3dDots = false;
// The D3D12OnVk device over vkd3d-proton's Vulkan device runs the port's CUDA kernels
static bool vkd3dCuda = false;

// The D3D12OnVk device over vkd3d-proton's Vulkan device runs the port's dot products
static bool Vkd3dDotProducts()
{
	return vulkanDevice && vkd3dDots &&
		D3D12OnVk::IntegerDotProducts(vulkanDevice.Get()) == D3D12OnVk::DotProducts::Preferred;
}

static void ReleaseVulkanDevice()
{
	if (vulkanDevice)
	{
		NetworkPort::Release(vulkanDevice.Get());
		FrameGenerator::ReleaseProfile(vulkanDevice.Get());
		D3D12OnVk::ReleaseHeld(vulkanDevice.Get());
	}

	vulkanDevice.Reset();
}

// FrameGenerator's view of the parameters where it runs on a D3D12OnVk device: the caller's resources become that
// device's, alive until the evaluation returns
class WrappedParameters : public NGXParameter
{
public:
	explicit WrappedParameters(NGXParameter& params) : params(params) {}

	void Set(const char* name, unsigned long long value) override { params.Set(name, value); }
	void Set(const char* name, float value) override { params.Set(name, value); }
	void Set(const char* name, double value) override { params.Set(name, value); }
	void Set(const char* name, unsigned int value) override { params.Set(name, value); }
	void Set(const char* name, int value) override { params.Set(name, value); }
	void Set(const char* name, ID3D11Resource* value) override { params.Set(name, value); }
	void Set(const char* name, ID3D12Resource* value) override { params.Set(name, value); }
	void Set(const char* name, void* value) override { params.Set(name, value); }

	NGXResult Get(const char* name, unsigned long long* value) const override { return params.Get(name, value); }
	NGXResult Get(const char* name, float* value) const override { return params.Get(name, value); }
	NGXResult Get(const char* name, double* value) const override { return params.Get(name, value); }
	NGXResult Get(const char* name, unsigned int* value) const override { return params.Get(name, value); }
	NGXResult Get(const char* name, int* value) const override { return params.Get(name, value); }
	NGXResult Get(const char* name, ID3D11Resource** value) const override { return params.Get(name, value); }
	NGXResult Get(const char* name, void** value) const override { return params.Get(name, value); }

	void Reset() override { params.Reset(); }

protected:
	NGXParameter& params;
};

// vkd3d-proton's resources as the Vulkan images behind them. A resource asked for twice is the same wrapped image,
// which tracks the layout it is in
class Vkd3dParameters : public WrappedParameters
{
public:
	Vkd3dParameters(NGXParameter& params, ID3D12Device* device, ID3D12DXVKInteropDevice1* interop)
		: WrappedParameters(params), device(device), interop(interop) {}

	NGXResult Get(const char* name, ID3D12Resource** value) const override
	{
		ID3D12Resource* resource = nullptr;
		if (params.Get(name, &resource) != NGX_SUCCESS || !resource)
			return NGX_FAIL;

		auto& wrapped = resources[resource];
		if (!wrapped)
		{
			UINT64 image = 0, offset = 0;
			VkFormat format = VK_FORMAT_UNDEFINED;
			if (FAILED(interop->GetVulkanResourceInfo1(resource, &image, &offset, &format)) || !image)
				return NGX_FAIL;

			wrapped.Attach(D3D12OnVk::WrapImage(device, reinterpret_cast<VkImage>(image), format, resource->GetDesc(),
				[interop = interop, resource](D3D12_RESOURCE_STATES state)
				{
					VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL;
					interop->GetVulkanImageLayout(resource, state, &layout);
					return layout;
				}));
		}

		if (!wrapped)
			return NGX_FAIL;

		*value = wrapped.Get();
		return NGX_SUCCESS;
	}

private:
	ID3D12Device* device;
	ID3D12DXVKInteropDevice1* interop;
	mutable std::map<ID3D12Resource*, ComPtr<ID3D12Resource>> resources;
};

// The D3D12OnVk device over vkd3d-proton's Vulkan device, for a D3D12 device that is vkd3d-proton's and whose Vulkan
// device runs the network port's cooperative matrix kernels, or its int8 dot product ones where the device prefers
// those (RDNA2): XeFG's shaders are as fast through vkd3d-proton itself, but its D3D12 has no int8 wave matrices, only
// the port's DXIL dot product kernels (WaveMatrix::Support::dots). Null for every other device.
// DLSSG_TO_XEFG_VKD3D_INTEROP=0 turns it off
static ID3D12Device* Vkd3dVulkanDevice(ID3D12Device* device, ComPtr<ID3D12DXVKInteropDevice1>& interop)
{
	char setting[8]{};
	if (GetEnvironmentVariableA("DLSSG_TO_XEFG_VKD3D_INTEROP", setting, sizeof(setting)) && setting[0] == '0')
		return nullptr;

	if (HRESULT hr = device->QueryInterface(IID_PPV_ARGS(&interop)); FAILED(hr))
	{
		Log::Debug("vkd3d-proton: no interop interface ({:X})", (uint32_t)hr);
		return nullptr;
	}

	D3D12OnVk::DeviceInfo info;
	info.vkd3d = true;
	info.getInstanceProcAddr = Vkd3dGetInstanceProcAddr();

	if (!info.getInstanceProcAddr || FAILED(interop->GetVulkanHandles(&info.instance, &info.physicalDevice, &info.device)) ||
		!info.device)
	{
		Log::Warn("vkd3d-proton: no Vulkan handles (vkGetInstanceProcAddr {})", (const void*)info.getInstanceProcAddr);
		interop.Reset();
		return nullptr;
	}

	// One game device at a time: a new one's features find the old one gone
	if (vulkanDevice && vulkanInfo.device != info.device)
		ReleaseVulkanDevice();

	if (!vulkanDevice)
	{
		// The device has to have enabled what the kernels use, which the GPU having it doesn't say
		const VkPhysicalDeviceFeatures2* features = nullptr;
		bool matrices = false, coordinates = false, subgroups = false, dots = false, addresses = false;
		interop->GetDeviceFeatures(&features);

		for (auto next = static_cast<const VkBaseInStructure*>(features ? features->pNext : nullptr); next; next = next->pNext)
		{
			if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR)
				matrices = reinterpret_cast<const VkPhysicalDeviceCooperativeMatrixFeaturesKHR*>(next)->cooperativeMatrix;
			else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES)
			{
				auto f = reinterpret_cast<const VkPhysicalDeviceVulkan13Features*>(next);
				subgroups = f->subgroupSizeControl && f->computeFullSubgroups;
				dots = f->shaderIntegerDotProduct;
			}
			else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES)
			{
				auto f = reinterpret_cast<const VkPhysicalDeviceVulkan12Features*>(next);
				info.halfFloats = f->shaderFloat16;
				addresses = f->bufferDeviceAddress;
			}
			else if (next->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_8_FEATURES_KHR)
			{
				info.depthColorCopies = reinterpret_cast<const VkPhysicalDeviceMaintenance8FeaturesKHR*>(next)->maintenance8;
			}
			else if (next->sType == static_cast<VkStructureType>(1000659000))
			{
				// VkPhysicalDeviceCooperativeMatrixMaintenance1FeaturesEXT, its fifth feature
				coordinates = reinterpret_cast<const VkBool32*>(next + 1)[4];
			}
		}

		// RADV compiles SPIR-V by what the GPU can do, whatever the device enabled: vkd3d-proton only enables the
		// element coordinates from 3.2 on
		VkPhysicalDeviceDriverProperties driver{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES };
		VkPhysicalDeviceProperties2 properties{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &driver };
		if (auto get = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(
			info.getInstanceProcAddr(info.instance, "vkGetPhysicalDeviceProperties2")))
			get(info.physicalDevice, &properties);

		// The CUDA kernels' extension (NVIDIA's driver: vkd3d-proton enables it for NVAPI's calls) and the device
		// addresses their buffers are reached by
		UINT count = 0;
		interop->GetDeviceExtensions(&count, nullptr);
		std::vector<const char*> extensions(count);
		if (FAILED(interop->GetDeviceExtensions(&count, extensions.data())))
			extensions.clear();
		const bool binaryImport = std::ranges::any_of(extensions, [](const char* extension)
			{ return extension && !strcmp(extension, VK_NVX_BINARY_IMPORT_EXTENSION_NAME); });
		const bool cuda = binaryImport && addresses;
		info.cudaKernels = cuda ? D3D12OnVk::DeviceInfo::Enabled::Yes : D3D12OnVk::DeviceInfo::Enabled::No;

		const bool enabled = matrices && coordinates && subgroups;
		if (!enabled && !cuda && driver.driverID != VK_DRIVER_ID_MESA_RADV)
		{
			Log::Info("vkd3d-proton: its Vulkan device has no cooperative matrices for the network port (matrices: {}, "
				"coordinates: {}, subgroup size: {}) and no CUDA kernels (VK_NVX_binary_import: {}, buffer addresses: "
				"{}), XeFG runs on its D3D12", matrices, coordinates, subgroups, binaryImport, addresses);
			interop.Reset();
			return nullptr;
		}

		if (!enabled && driver.driverID == VK_DRIVER_ID_MESA_RADV)
			Log::Info("vkd3d-proton: cooperative matrix features not enabled on its device (matrices: {}, coordinates: {}, "
				"subgroup size: {}), RADV takes them anyway where the GPU has them; int8 dot products: {}", matrices,
				coordinates, subgroups, dots);

		// The dot product kernels (RADV): vkd3d-proton enables both wherever the GPU has them
		vkd3dDots = dots && subgroups;

		vulkanInfo = info;
		vulkanDevice.Attach(D3D12OnVk::CreateDevice(vulkanInfo));
		vkd3dCuda = vulkanDevice && NvCuda::Supported(vulkanDevice.Get(), 0);
	}

	const bool cooperative = vulkanDevice && D3D12OnVk::CooperativeMatrices(vulkanDevice.Get());
	const bool dotProducts = Vkd3dDotProducts();
	if (!cooperative && !dotProducts && !vkd3dCuda)
	{
		interop.Reset();
		return nullptr;
	}

	static const bool logged = (Log::Info("vkd3d-proton: XeFG can run on its Vulkan device, for {}",
		dotProducts ? "int8 dot products" : cooperative ? "cooperative matrices" : "CUDA kernels"), true);
	return vulkanDevice.Get();
}

static NGXResult Init()
{
	static const bool logged = []
		{
			Log::Info("dlssg-to-xefg, XeFG replacing DLSS Frame Generation. Free software under GPLv3, if you paid for "
				"it you've been scammed");
			return true;
		}();

	return XeFG::Load() ? NGX_SUCCESS : NGX_FAIL_FEATURE_NOT_SUPPORTED;
}

// Where a feature on vkd3d-proton runs: on its Vulkan device where that runs the network port's cooperative matrix or
// dot product kernels, unless the tab's switch, shown then, says its D3D12. That side runs XeFG's own shaders, or
// AMD's intrinsics, LinAlg or the port's dot products (its DXIL kernels) where it has them.
// The Vulkan device's CUDA kernels only bring XeFG there while they are what would run: Auto's, as long as they
// haven't failed there, or picked in the tab, which offers them for it. The switch then sends them to NVAPI's on
// vkd3d-proton's D3D12
static bool OnVkd3dVulkan(const FeatureHandle& feature)
{
	const bool device = feature.interop && vulkanDevice;
	const bool dots = device && Vkd3dDotProducts();
	const bool matrices = device && D3D12OnVk::CooperativeMatrices(vulkanDevice.Get()) && !NetworkPort::MatricesFailed(vulkanDevice.Get());
	const auto picked = Plugin::options.waveMatrices.load();
	Plugin::vkd3dCuda = device && vkd3dCuda;
	const bool cuda = Plugin::vkd3dCuda && (picked == Plugin::WaveMatrices::Cuda ||
		(picked == Plugin::WaveMatrices::Auto && !NetworkPort::CudaFailed(vulkanDevice.Get())));
	const bool vulkan = dots || matrices || cuda;

	Plugin::vkd3dVulkanAvailable = vulkan;
	return vulkan && Plugin::options.vkd3dVulkan;
}

static NGXResult CreateFrameGenerator(ID3D12Device* device, NGXHandle** handle)
{
	static std::atomic_uint32_t nextId = 1;
	Idle::Created();

	// The XeFG context is created on the first evaluation, once the resources are known
	auto feature = new FeatureHandle{ { nextId++ } };
	feature->device = device;

	if (!D3D12OnVk::IsDevice(device) && Vkd3dVulkanDevice(device, feature->interop))
		feature->onVulkan = OnVkd3dVulkan(*feature);

	feature->generator = std::make_shared<FrameGenerator>(feature->onVulkan ? vulkanDevice.Get() : device);
	*handle = feature;

	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_Init(unsigned long long, const wchar_t*, ID3D12Device*, const void*, uint32_t)
{
	return Init();
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_Init_Ext(unsigned long long, const wchar_t*, ID3D12Device*, uint32_t,
	const void*)
{
	return Init();
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_Shutdown()
{
	DeferredDestroy::Collect(true);
	Idle::Shutdown();
	DeferredDestroy::Collect(true); // what that couldn't free yet
	FrameGenerator::LeaveDriver();
	ReleaseVulkanDevice();
	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_Shutdown1(ID3D12Device*) { return NVSDK_NGX_D3D12_Shutdown(); }

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_GetScratchBufferSize(uint32_t, const NGXParameter*, size_t* size)
{
	if (!size)
		return NGX_FAIL_INVALID_PARAMETER;

	*size = 0;
	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_GetFeatureRequirements(IDXGIAdapter*, const void*,
	NGXFeatureRequirement* requirement)
{
	if (!requirement)
		return NGX_FAIL_INVALID_PARAMETER;

	requirement->FeatureSupported = 0;
	requirement->MinHWArchitecture = 0;
	strcpy_s(requirement->MinOSVersion, "10.0.0");

	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_CreateFeature(ID3D12GraphicsCommandList* cmdList, uint32_t feature,
	NGXParameter* params, NGXHandle** handle)
{
	if (!cmdList || !params || !handle)
		return NGX_FAIL_INVALID_PARAMETER;

	if (feature != NGX_FEATURE_FRAME_GENERATION || Init() != NGX_SUCCESS)
		return NGX_FAIL_FEATURE_NOT_SUPPORTED;

	ComPtr<ID3D12Device> device;
	if (FAILED(cmdList->GetDevice(IID_PPV_ARGS(&device))))
		return NGX_FAIL_PLATFORM_ERROR;

	return CreateFrameGenerator(device.Get(), handle);
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_ReleaseFeature(NGXHandle* handle)
{
	if (!handle)
		return NGX_FAIL_INVALID_PARAMETER;

	auto feature = static_cast<FeatureHandle*>(handle);
	FrameGenerator::Retire(std::move(feature->generator));
	delete feature;
	if (Idle::Released())
		FrameGenerator::LeaveDriver();

	return NGX_SUCCESS;
}

// OptiScaler's cooperative capture, which lets the game's next frame run beside a set's generated frames. Before each
// set's first evaluation (DLSSG.MultiFrameIndex 1) OptiScaler sets uint OptiScaler.DLSSG.InputsCaptured to 0, and may
// set pointer OptiScaler.DLSSG.CaptureList to an open command list of its own, of the evaluation's type and device, that
// runs right before the evaluation's list with the game's resources in the same states. The dll then records every read
// of the game's resources for the whole set into it (FrameGenerator::Evaluate), leaves them in their states, and sets
// InputsCaptured and CaptureListUsed (both 0 before) to 1: OptiScaler may let the game's next frame run once that list
// is done. The list may hold OptiScaler's own commands already (its HUD fixup), recorded before the evaluation.
// Without a capture list, InputsCaptured = 1 says that the set's later evaluations read none of them, only the dll's
// copies: the game may run once the first evaluation's list is done (CaptureListUsed stays 0, as it does wherever the
// list was refused). Wherever that isn't so both stay 0, and OptiScaler waits for the whole set as before. Without OptiScaler (neither parameter) nothing changes. PopulateParameters tells OptiScaler the dll takes
// part, on D3D12: the Vulkan exports have no D3D12 command lists to take
namespace CooperativeCapture
{
	// What the log said last of the capture list and of InputsCaptured, it speaks again when that changes. A host can
	// change it with every set (one that gives a capture list every other frame), so only the first changes are Info
	static std::mutex lock;
	static std::string listLogged, capturedLogged;
	static uint32_t changes = 0;
	constexpr uint32_t InfoChanges = 32;

	static void Say(std::string& logged, std::string state)
	{
		std::scoped_lock guard(lock);
		if (state == logged)
			return;

		if (++changes < InfoChanges)
			Log::Info("{}", state);
		else if (changes == InfoChanges)
			Log::Info("{} (further changes of OptiScaler's capture are logged at debug level)", state);
		else
			Log::Debug("{}", state);

		logged = std::move(state);
	}

	// At a set's first evaluation: whether the caller asks for InputsCaptured
	static bool Asked(const NGXParameter& params)
	{
		unsigned int captured = 0;
		return params.Get("OptiScaler.DLSSG.InputsCaptured", &captured) == NGX_SUCCESS ||
			params.GetOr<void*>("OptiScaler.DLSSG.CaptureList", nullptr);
	}

	// The caller's capture list where it can take the capture, else nullptr. state: which, and why for the log
	static ID3D12GraphicsCommandList* List(const NGXParameter& params, ID3D12GraphicsCommandList* cmdList,
		std::string& state)
	{
		auto list = static_cast<ID3D12GraphicsCommandList*>(params.GetOr<void*>("OptiScaler.DLSSG.CaptureList", nullptr));
		if (!list)
		{
			state = "OptiScaler gives no capture list, a set's capture runs in its first evaluation's list";
			return nullptr;
		}

		// Devices through ReShade's proxies, which hand out their own
		ComPtr<ID3D12Device> device, listDevice;
		if (list->GetType() != cmdList->GetType())
		{
			state = std::format("OptiScaler's capture list refused: of command list type {}, the evaluation's is {}",
				(int)list->GetType(), (int)cmdList->GetType());
		}
		else if (FAILED(WithoutReShade(cmdList)->GetDevice(IID_PPV_ARGS(&device))) ||
			FAILED(WithoutReShade(list)->GetDevice(IID_PPV_ARGS(&listDevice))) || device.Get() != listDevice.Get())
		{
			state = "OptiScaler's capture list refused: of another device than the evaluation's";
		}
		else
		{
			state = "OptiScaler's capture list takes each set's reads of the game's resources";
			return list;
		}

		return nullptr;
	}

	// After a set's first evaluation: InputsCaptured, and CaptureListUsed where the set's reads of the game's resources
	// went to the capture list (listUsed: the generator was given it). Set to 0 too, should a 1 of an earlier set be
	// left. Whether InputsCaptured is 1
	static bool Report(NGXParameter& params, const FrameGenerator& generator, std::string listState, bool listUsed)
	{
		const char* notCaptured = generator.NotCaptured();
		params.Set("OptiScaler.DLSSG.InputsCaptured", notCaptured ? 0u : 1u);
		params.Set("OptiScaler.DLSSG.CaptureListUsed", !notCaptured && listUsed ? 1u : 0u);

		Say(listLogged, std::move(listState));
		Say(capturedLogged, notCaptured ? std::format("OptiScaler.DLSSG.InputsCaptured stays 0: {}", notCaptured)
			: listUsed ? "OptiScaler.DLSSG.InputsCaptured = 1: nothing after the capture list reads the game's resources"
			: "OptiScaler.DLSSG.InputsCaptured = 1: a set's later evaluations read only the dll's copies");

		return !notCaptured;
	}
} // namespace CooperativeCapture

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_EvaluateFeature(ID3D12GraphicsCommandList* cmdList, const NGXHandle* handle,
	NGXParameter* params, void*)
{
	if (!cmdList || !handle || !params)
		return NGX_FAIL_INVALID_PARAMETER;

	DeferredDestroy::Collect();

	// The handle is ours, const only in NGX's signature
	auto feature = const_cast<FeatureHandle*>(static_cast<const FeatureHandle*>(handle));
	const bool first = params->GetOr<uint32_t>("DLSSG.MultiFrameIndex", 1) <= 1;

	// A feature moves between vkd3d-proton's D3D12 and its Vulkan device with a new generator at the next pair's
	// first frame: for the tab's switch, and when the Vulkan device's matrices turn out not to be the kernels'
	if (const bool wanted = feature->interop && OnVkd3dVulkan(*feature); wanted != feature->onVulkan && first)
	{
		Log::Info("vkd3d-proton: XeFG moves to its {}", wanted ? "Vulkan device" : "D3D12");
		FrameGenerator::Retire(std::move(feature->generator));
		feature->generator = std::make_shared<FrameGenerator>(wanted ? vulkanDevice.Get() : feature->device.Get());
		feature->onVulkan = wanted;
	}

	// OptiScaler's cooperative capture, at a set's first evaluation
	const bool asked = first && CooperativeCapture::Asked(*params);
	std::string captureState;
	ID3D12GraphicsCommandList* const captureList =
		asked ? CooperativeCapture::List(*params, cmdList, captureState) : nullptr;

	if (first)
		feature->capturedBy = nullptr;

	// The feature's generator evaluates, and at a set's first evaluation tells OptiScaler what it asks
	const auto evaluate = [&](ID3D12GraphicsCommandList* list, const NGXParameter& parameters,
		ID3D12GraphicsCommandList* capture)
		{
			// The set's copies went with the generator that made them (vkd3d-proton's interop gave up mid-set). They are
			// images of the Vulkan device, which only a Vulkan command buffer of the interop that just failed could
			// read, and this generator would read the game's back buffer, which the game may be writing already. So the
			// set's remaining evaluations record nothing and leave the output as it was, a stale frame instead of a
			// failure, which can make Streamline turn frame generation off
			if (!first && feature->capturedBy && feature->capturedBy != feature->generator.get())
			{
				static const bool logged = (Log::Warn("OptiScaler's capture: a set's copies went with the generator "
					"that made them, its remaining evaluations leave their outputs as they were"), true);
				return NGX_SUCCESS;
			}

			const NGXResult result = feature->generator->Evaluate(list, parameters, capture, asked);
			if (asked &&
				CooperativeCapture::Report(*params, *feature->generator, std::move(captureState), capture != nullptr))
			{
				feature->capturedBy = feature->generator.get();
			}

			return result;
		};

	if (!feature->onVulkan)
		return evaluate(cmdList, *params, captureList);

	// vkd3d-proton hands out the Vulkan command buffer its list records into, and takes its own state for lost
	if (!vulkanDevice)
		return NGX_FAIL_INVALID_PARAMETER;

	const auto vkd3dList = WithoutReShade(cmdList);
	VkCommandBuffer commandBuffer = VK_NULL_HANDLE;
	if (HRESULT hr = feature->interop->BeginVkCommandBufferInterop(vkd3dList.Get(), &commandBuffer);
		FAILED(hr) || !commandBuffer)
	{
		// Another mod's proxy of the command list: D3D12 takes those, so the feature stays there
		Log::Warn("vkd3d-proton: no Vulkan command buffer for the command list ({:X}), XeFG runs on its D3D12",
			(uint32_t)hr);
		Plugin::vkd3dVulkanAvailable = false;
		FrameGenerator::Retire(std::move(feature->generator));
		feature->generator = std::make_shared<FrameGenerator>(feature->device.Get());
		feature->interop.Reset();
		feature->onVulkan = false;
		return evaluate(cmdList, *params, captureList);
	}

	// OptiScaler's capture list is wrapped first: XeFG's own command lists record into the command buffer wrapped last
	// (D3D12OnVk's current), the evaluation's. The FrameGenerator gives the game's images the capture borrowed back at
	// the capture list's end
	ComPtr<ID3D12GraphicsCommandList> vkd3dCapture, wrappedCapture;
	if (captureList)
	{
		vkd3dCapture = WithoutReShade(captureList);
		VkCommandBuffer captureBuffer = VK_NULL_HANDLE;
		if (HRESULT hr = feature->interop->BeginVkCommandBufferInterop(vkd3dCapture.Get(), &captureBuffer);
			FAILED(hr) || !captureBuffer)
		{
			captureState = std::format("OptiScaler's capture list refused: vkd3d-proton gives no Vulkan command buffer "
				"for it ({:X}), a set's capture runs in its first evaluation's list", (uint32_t)hr);
			vkd3dCapture.Reset();
		}
		else
			wrappedCapture.Attach(D3D12OnVk::WrapCommandBuffer(vulkanDevice.Get(), captureBuffer));
	}

	ComPtr<ID3D12GraphicsCommandList> wrapped;
	wrapped.Attach(D3D12OnVk::WrapCommandBuffer(vulkanDevice.Get(), commandBuffer));

	Vkd3dParameters vkd3dParams(*params, vulkanDevice.Get(), feature->interop.Get());
	const NGXResult result = evaluate(wrapped.Get(), vkd3dParams, wrappedCapture.Get());
	D3D12OnVk::RestoreLayouts(wrapped.Get());

	if (vkd3dCapture)
		feature->interop->EndVkCommandBufferInterop(vkd3dCapture.Get());

	feature->interop->EndVkCommandBufferInterop(vkd3dList.Get());
	return result;
}

static NGXResult GetCurrentSettingsCallback(NGXHandle* handle, NGXParameter* params)
{
	if (!handle || !params)
		return NGX_FAIL_INVALID_PARAMETER;

	params->Set("DLSSG.MustCallEval", 1);
	params->Set("DLSSG.BurstCaptureRunning", 0);

	return NGX_SUCCESS;
}

static NGXResult EstimateVRAMCallback(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
	uint32_t, size_t* estimatedSize)
{
	// A guess, same as dlssg-to-fsr3
	if (estimatedSize)
		*estimatedSize = 300 * 1024 * 1024;

	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_D3D12_PopulateParameters_Impl(NGXParameter* params)
{
	if (!params)
		return NGX_FAIL_INVALID_PARAMETER;

	params->Set("DLSSG.GetCurrentSettingsCallback", reinterpret_cast<void*>(&GetCurrentSettingsCallback));
	params->Set("DLSSG.EstimateVRAMCallback", reinterpret_cast<void*>(&EstimateVRAMCallback));
	params->Set("DLSSG.MultiFrameCountMax", (int)FrameGenerator::MaxFrames);
	// Asked before Init too (OptiScaler does when it loads this dll), XeFG is searched for once
	params->Set("FrameInterpolation.SupportsInterpolationTime", XeFG::Load() && XeFG::SupportsTime() ? 1 : 0);
	// See CooperativeCapture
	params->Set("OptiScaler.DLSSG.SupportsCaptureList", 1u);

	return NGX_SUCCESS;
}

// Vulkan, the same exports as OptiScaler calls them. Images become D3D12OnVk resources
class VulkanParameters : public WrappedParameters
{
public:
	VulkanParameters(NGXParameter& params, ID3D12Device* device) : WrappedParameters(params), device(device) {}

	NGXResult Get(const char* name, ID3D12Resource** value) const override
	{
		void* pointer = nullptr;
		if (params.Get(name, &pointer) != NGX_SUCCESS || !pointer)
			return NGX_FAIL;

		auto resource = static_cast<const NGXResourceVK*>(pointer);
		if (resource->Type != NGX_RESOURCE_VK_TYPE_IMAGE_VIEW)
			return NGX_FAIL;

		auto& info = resource->Resource.ImageViewInfo;
		ComPtr<ID3D12Resource> wrapped;
		wrapped.Attach(D3D12OnVk::WrapImage(device, info.Image, info.Format, info.Width, info.Height, resource->ReadWrite));
		if (!wrapped)
			return NGX_FAIL;

		*value = wrapped.Get();
		resources.push_back(std::move(wrapped));
		return NGX_SUCCESS;
	}

private:
	ID3D12Device* device;
	mutable std::vector<ComPtr<ID3D12Resource>> resources;
};

static NGXResult VulkanInit(VkInstance instance, VkPhysicalDevice physicalDevice, VkDevice device,
	PFN_vkGetInstanceProcAddr getInstanceProcAddr, PFN_vkGetDeviceProcAddr getDeviceProcAddr)
{
	if (!getInstanceProcAddr)
	{
		getInstanceProcAddr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
			GetProcAddress(LoadLibraryW(L"vulkan-1.dll"), "vkGetInstanceProcAddr"));
	}

	vulkanInfo = { getInstanceProcAddr, getDeviceProcAddr, instance, physicalDevice, device };
	return Init();
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_Init(unsigned long long, const wchar_t*, VkInstance instance,
	VkPhysicalDevice physicalDevice, VkDevice device, PFN_vkGetInstanceProcAddr getInstanceProcAddr,
	PFN_vkGetDeviceProcAddr getDeviceProcAddr, const void*, uint32_t)
{
	return VulkanInit(instance, physicalDevice, device, getInstanceProcAddr, getDeviceProcAddr);
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_Init_Ext(unsigned long long, const wchar_t*, VkInstance instance,
	VkPhysicalDevice physicalDevice, VkDevice device, uint32_t, const void*)
{
	return VulkanInit(instance, physicalDevice, device, nullptr, nullptr);
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_Init_Ext2(unsigned long long, const wchar_t*, VkInstance instance,
	VkPhysicalDevice physicalDevice, VkDevice device, PFN_vkGetInstanceProcAddr getInstanceProcAddr,
	PFN_vkGetDeviceProcAddr getDeviceProcAddr, uint32_t, const void*)
{
	return VulkanInit(instance, physicalDevice, device, getInstanceProcAddr, getDeviceProcAddr);
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_Shutdown()
{
	DeferredDestroy::Collect(true);
	ReleaseVulkanDevice();
	return NGX_SUCCESS;
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_Shutdown1(VkDevice) { return NVSDK_NGX_VULKAN_Shutdown(); }

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_GetScratchBufferSize(uint32_t feature, const NGXParameter* params, size_t* size)
{
	return NVSDK_NGX_D3D12_GetScratchBufferSize(feature, params, size);
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_GetFeatureRequirements(VkInstance, VkPhysicalDevice, const void* info,
	NGXFeatureRequirement* requirement)
{
	return NVSDK_NGX_D3D12_GetFeatureRequirements(nullptr, info, requirement);
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_CreateFeature1(VkDevice, VkCommandBuffer cmdBuffer, uint32_t feature,
	NGXParameter* params, NGXHandle** handle)
{
	if (!cmdBuffer || !params || !handle)
		return NGX_FAIL_INVALID_PARAMETER;

	if (feature != NGX_FEATURE_FRAME_GENERATION || Init() != NGX_SUCCESS || !vulkanInfo.device)
		return NGX_FAIL_FEATURE_NOT_SUPPORTED;

	if (!vulkanDevice)
		vulkanDevice.Attach(D3D12OnVk::CreateDevice(vulkanInfo));

	if (!vulkanDevice)
		return NGX_FAIL_PLATFORM_ERROR;

	return CreateFrameGenerator(vulkanDevice.Get(), handle);
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_CreateFeature(VkCommandBuffer cmdBuffer, uint32_t feature, NGXParameter* params,
	NGXHandle** handle)
{
	return NVSDK_NGX_VULKAN_CreateFeature1(vulkanInfo.device, cmdBuffer, feature, params, handle);
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_ReleaseFeature(NGXHandle* handle) { return NVSDK_NGX_D3D12_ReleaseFeature(handle); }

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_EvaluateFeature(VkCommandBuffer cmdBuffer, const NGXHandle* handle,
	NGXParameter* params, void*)
{
	if (!cmdBuffer || !handle || !params || !vulkanDevice)
		return NGX_FAIL_INVALID_PARAMETER;

	DeferredDestroy::Collect();

	ComPtr<ID3D12GraphicsCommandList> cmdList;
	cmdList.Attach(D3D12OnVk::WrapCommandBuffer(vulkanDevice.Get(), cmdBuffer));

	VulkanParameters vulkanParams(*params, vulkanDevice.Get());
	return static_cast<const FeatureHandle*>(handle)->generator->Evaluate(cmdList.Get(), vulkanParams);
}

NGX_EXPORT NGXResult NVSDK_NGX_VULKAN_PopulateParameters_Impl(NGXParameter* params)
{
	const NGXResult result = NVSDK_NGX_D3D12_PopulateParameters_Impl(params);

	// Its command lists are D3D12's, see CooperativeCapture
	if (params)
		params->Set("OptiScaler.DLSSG.SupportsCaptureList", 0u);

	return result;
}
