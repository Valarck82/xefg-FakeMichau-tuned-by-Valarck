#include "D3D12OnVk.h"
#include "D3D12Vtables.h"
#include "TunedMap.h"
#include "TunedWaits.h"
#include "Log.h"
#include "NetworkPort.h"
#include "Plugin.h"
#include "RealVendor.h"
#include "WaveMatrix.h"

#include "shaders/PortCudaCopy.h"
#include "shaders/PortCudaHalf.h"

#include <dxil_spirv_c.h>
#include <wrl/client.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <map>
#include <mutex>
#include <span>
#include <vector>

namespace
{
	// Formats
	struct Format
	{
		DXGI_FORMAT dxgi;
		VkFormat vk;
		uint32_t bytes;
	};

	// Typed formats come first, so they win the Vulkan to DXGI lookup. Typeless ones map to a format of their class,
	// every image is created mutable
	constexpr Format Formats[] = {
		{ DXGI_FORMAT_R32G32B32A32_FLOAT, VK_FORMAT_R32G32B32A32_SFLOAT, 16 },
		{ DXGI_FORMAT_R32G32B32A32_UINT, VK_FORMAT_R32G32B32A32_UINT, 16 },
		{ DXGI_FORMAT_R32G32B32A32_SINT, VK_FORMAT_R32G32B32A32_SINT, 16 },
		{ DXGI_FORMAT_R16G16B16A16_FLOAT, VK_FORMAT_R16G16B16A16_SFLOAT, 8 },
		{ DXGI_FORMAT_R16G16B16A16_UNORM, VK_FORMAT_R16G16B16A16_UNORM, 8 },
		{ DXGI_FORMAT_R16G16B16A16_UINT, VK_FORMAT_R16G16B16A16_UINT, 8 },
		{ DXGI_FORMAT_R16G16B16A16_SNORM, VK_FORMAT_R16G16B16A16_SNORM, 8 },
		{ DXGI_FORMAT_R16G16B16A16_SINT, VK_FORMAT_R16G16B16A16_SINT, 8 },
		{ DXGI_FORMAT_R32G32_FLOAT, VK_FORMAT_R32G32_SFLOAT, 8 },
		{ DXGI_FORMAT_R32G32_UINT, VK_FORMAT_R32G32_UINT, 8 },
		{ DXGI_FORMAT_R32G32_SINT, VK_FORMAT_R32G32_SINT, 8 },
		{ DXGI_FORMAT_R10G10B10A2_UNORM, VK_FORMAT_A2B10G10R10_UNORM_PACK32, 4 },
		{ DXGI_FORMAT_R10G10B10A2_UINT, VK_FORMAT_A2B10G10R10_UINT_PACK32, 4 },
		{ DXGI_FORMAT_R11G11B10_FLOAT, VK_FORMAT_B10G11R11_UFLOAT_PACK32, 4 },
		{ DXGI_FORMAT_R9G9B9E5_SHAREDEXP, VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, 4 },
		{ DXGI_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM, 4 },
		{ DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, VK_FORMAT_R8G8B8A8_SRGB, 4 },
		{ DXGI_FORMAT_R8G8B8A8_UINT, VK_FORMAT_R8G8B8A8_UINT, 4 },
		{ DXGI_FORMAT_R8G8B8A8_SNORM, VK_FORMAT_R8G8B8A8_SNORM, 4 },
		{ DXGI_FORMAT_R8G8B8A8_SINT, VK_FORMAT_R8G8B8A8_SINT, 4 },
		{ DXGI_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_B8G8R8A8_UNORM, 4 },
		{ DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, VK_FORMAT_B8G8R8A8_SRGB, 4 },
		{ DXGI_FORMAT_R16G16_FLOAT, VK_FORMAT_R16G16_SFLOAT, 4 },
		{ DXGI_FORMAT_R16G16_UNORM, VK_FORMAT_R16G16_UNORM, 4 },
		{ DXGI_FORMAT_R16G16_UINT, VK_FORMAT_R16G16_UINT, 4 },
		{ DXGI_FORMAT_R16G16_SNORM, VK_FORMAT_R16G16_SNORM, 4 },
		{ DXGI_FORMAT_R16G16_SINT, VK_FORMAT_R16G16_SINT, 4 },
		{ DXGI_FORMAT_R32_FLOAT, VK_FORMAT_R32_SFLOAT, 4 },
		{ DXGI_FORMAT_R32_UINT, VK_FORMAT_R32_UINT, 4 },
		{ DXGI_FORMAT_R32_SINT, VK_FORMAT_R32_SINT, 4 },
		{ DXGI_FORMAT_D32_FLOAT, VK_FORMAT_D32_SFLOAT, 4 },
		{ DXGI_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D24_UNORM_S8_UINT, 4 },
		{ DXGI_FORMAT_D32_FLOAT_S8X24_UINT, VK_FORMAT_D32_SFLOAT_S8_UINT, 8 },
		{ DXGI_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8_UNORM, 2 },
		{ DXGI_FORMAT_R8G8_UINT, VK_FORMAT_R8G8_UINT, 2 },
		{ DXGI_FORMAT_R8G8_SNORM, VK_FORMAT_R8G8_SNORM, 2 },
		{ DXGI_FORMAT_R8G8_SINT, VK_FORMAT_R8G8_SINT, 2 },
		{ DXGI_FORMAT_R16_FLOAT, VK_FORMAT_R16_SFLOAT, 2 },
		{ DXGI_FORMAT_R16_UNORM, VK_FORMAT_R16_UNORM, 2 },
		{ DXGI_FORMAT_R16_UINT, VK_FORMAT_R16_UINT, 2 },
		{ DXGI_FORMAT_R16_SNORM, VK_FORMAT_R16_SNORM, 2 },
		{ DXGI_FORMAT_R16_SINT, VK_FORMAT_R16_SINT, 2 },
		{ DXGI_FORMAT_D16_UNORM, VK_FORMAT_D16_UNORM, 2 },
		{ DXGI_FORMAT_R8_UNORM, VK_FORMAT_R8_UNORM, 1 },
		{ DXGI_FORMAT_R8_UINT, VK_FORMAT_R8_UINT, 1 },
		{ DXGI_FORMAT_R8_SNORM, VK_FORMAT_R8_SNORM, 1 },
		{ DXGI_FORMAT_R8_SINT, VK_FORMAT_R8_SINT, 1 },
		{ DXGI_FORMAT_R32G32B32A32_TYPELESS, VK_FORMAT_R32G32B32A32_SFLOAT, 16 },
		{ DXGI_FORMAT_R16G16B16A16_TYPELESS, VK_FORMAT_R16G16B16A16_SFLOAT, 8 },
		{ DXGI_FORMAT_R32G32_TYPELESS, VK_FORMAT_R32G32_SFLOAT, 8 },
		{ DXGI_FORMAT_R10G10B10A2_TYPELESS, VK_FORMAT_A2B10G10R10_UNORM_PACK32, 4 },
		{ DXGI_FORMAT_R8G8B8A8_TYPELESS, VK_FORMAT_R8G8B8A8_UNORM, 4 },
		{ DXGI_FORMAT_B8G8R8A8_TYPELESS, VK_FORMAT_B8G8R8A8_UNORM, 4 },
		{ DXGI_FORMAT_R16G16_TYPELESS, VK_FORMAT_R16G16_SFLOAT, 4 },
		{ DXGI_FORMAT_R32_TYPELESS, VK_FORMAT_R32_SFLOAT, 4 },
		{ DXGI_FORMAT_R8G8_TYPELESS, VK_FORMAT_R8G8_UNORM, 2 },
		{ DXGI_FORMAT_R16_TYPELESS, VK_FORMAT_R16_SFLOAT, 2 },
		{ DXGI_FORMAT_R8_TYPELESS, VK_FORMAT_R8_UNORM, 1 },
	};

	const Format* FindFormat(DXGI_FORMAT format)
	{
		auto it = std::ranges::find(Formats, format, &Format::dxgi);
		if (it == std::end(Formats))
		{
			Log::Error("D3D12OnVk: unsupported DXGI format {}", (int)format);
			return nullptr;
		}

		return it;
	}

	const Format* FindFormat(VkFormat format)
	{
		auto it = std::ranges::find(Formats, format, &Format::vk);
		return it == std::end(Formats) ? nullptr : it;
	}

	bool IsDepth(VkFormat format)
	{
		return format == VK_FORMAT_D32_SFLOAT || format == VK_FORMAT_D16_UNORM || format == VK_FORMAT_D24_UNORM_S8_UINT ||
			format == VK_FORMAT_D32_SFLOAT_S8_UINT;
	}

	VkImageAspectFlags Aspect(VkFormat format)
	{
		if (format == VK_FORMAT_D24_UNORM_S8_UINT || format == VK_FORMAT_D32_SFLOAT_S8_UINT)
			return VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;

		return IsDepth(format) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
	}

	// The image format for a resource, typeless depth resources become depth formats
	const Format* ResourceFormat(const D3D12_RESOURCE_DESC& desc)
	{
		DXGI_FORMAT format = desc.Format;
		if (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
		{
			if (format == DXGI_FORMAT_R32_TYPELESS)
				format = DXGI_FORMAT_D32_FLOAT;
			else if (format == DXGI_FORMAT_R16_TYPELESS)
				format = DXGI_FORMAT_D16_UNORM;
		}

		return FindFormat(format);
	}

	// COM objects. Their vtables are built by hand: every slot starts out as a stub logging the method it stands for,
	// then the implemented methods replace theirs
	struct Stub
	{
		const char* family;
		const char* method;
		std::atomic_bool logged;
	};

	HRESULT UnimplementedCall(Stub& stub)
	{
		if (!stub.logged.exchange(true))
			Log::Warn("D3D12OnVk: {}::{} isn't implemented", stub.family, stub.method);

		return E_NOTIMPL;
	}

	using Methods = std::initializer_list<std::pair<const char*, void*>>;

	// common holds the IUnknown/ID3D12Object/ID3D12DeviceChild methods, the ones a family lacks are skipped. Two
	// families can be built at once: XeFG creates its pipelines on worker threads while its Init goes on. So they share
	// nothing, each has its own stubs
	void** BuildVTable(const char* family, std::span<const char* const> names, Methods common, Methods methods)
	{
		constexpr size_t StubSize = 32;

		auto vtable = new void*[names.size()];
		auto stubs = new Stub[names.size()]{};
		auto code = static_cast<uint8_t*>(VirtualAlloc(nullptr, names.size() * StubSize, MEM_COMMIT | MEM_RESERVE,
			PAGE_EXECUTE_READWRITE));

		for (size_t i = 0; i < names.size(); i++)
		{
			stubs[i].family = family;
			stubs[i].method = names[i];

			// mov rcx, stub ; mov rax, UnimplementedCall ; jmp rax
			uint8_t* p = code + i * StubSize;
			uint64_t stub = reinterpret_cast<uint64_t>(&stubs[i]);
			uint64_t target = reinterpret_cast<uint64_t>(&UnimplementedCall);
			vtable[i] = p;
			*p++ = 0x48, *p++ = 0xB9, memcpy(p, &stub, 8), p += 8;
			*p++ = 0x48, *p++ = 0xB8, memcpy(p, &target, 8), p += 8;
			*p++ = 0xFF, *p++ = 0xE0;
		}

		FlushInstructionCache(GetCurrentProcess(), code, names.size() * StubSize);

		auto set = [&](const char* name, void* function, bool required)
			{
				auto it = std::ranges::find_if(names, [name](const char* n) { return strcmp(n, name) == 0; });
				if (it != names.end())
					vtable[it - names.begin()] = function;
				else if (required)
					Log::Error("D3D12OnVk: {} has no method {}", family, name);
			};

		for (auto& [name, function] : common)
			set(name, function, false);

		for (auto& [name, function] : methods)
			set(name, function, true);

		return vtable;
	}

#define METHOD(Type, Name) { #Name, reinterpret_cast<void*>(&Type::Name) }

	struct Device;

	struct Object
	{
		void** vtable = nullptr;
		std::atomic<ULONG> refs = 1;
		Device* device = nullptr; // itself for the device
		std::span<const IID> iids;
		void (*destroy)(Object*) = nullptr;

		static HRESULT STDMETHODCALLTYPE QueryInterface(Object* self, REFIID riid, void** object)
		{
			if (!object)
				return E_POINTER;

			if (std::ranges::find(self->iids, riid) == self->iids.end())
			{
				*object = nullptr;
				return E_NOINTERFACE;
			}

			AddRef(self);
			*object = self;
			return S_OK;
		}

		static ULONG STDMETHODCALLTYPE AddRef(Object* self) { return ++self->refs; }

		static ULONG STDMETHODCALLTYPE Release(Object* self)
		{
			ULONG refs = --self->refs;
			if (refs == 0)
				self->destroy(self);

			return refs;
		}

		static HRESULT STDMETHODCALLTYPE GetPrivateData(Object*, REFGUID, UINT* size, void*)
		{
			if (size)
				*size = 0;

			return DXGI_ERROR_NOT_FOUND;
		}

		static HRESULT STDMETHODCALLTYPE SetPrivateData(Object*, REFGUID, UINT, const void*) { return S_OK; }
		static HRESULT STDMETHODCALLTYPE SetPrivateDataInterface(Object*, REFGUID, const IUnknown*) { return S_OK; }
		static HRESULT STDMETHODCALLTYPE SetName(Object*, LPCWSTR) { return S_OK; }

		static HRESULT STDMETHODCALLTYPE GetDevice(Object* self, REFIID riid, void** device)
		{
			return QueryInterface(reinterpret_cast<Object*>(self->device), riid, device);
		}
	};

	const Methods CommonMethods = {
		METHOD(Object, QueryInterface),
		METHOD(Object, AddRef),
		METHOD(Object, Release),
		METHOD(Object, GetPrivateData),
		METHOD(Object, SetPrivateData),
		METHOD(Object, SetPrivateDataInterface),
		METHOD(Object, SetName),
		METHOD(Object, GetDevice),
	};

	template <class T> T* New(Device* device)
	{
		auto object = new T();
		object->vtable = T::VTable();
		object->iids = T::Iids;
		object->device = device ? device : reinterpret_cast<Device*>(object);
		object->destroy = [](Object* o)
			{
				auto device = reinterpret_cast<Object*>(o->device);
				delete static_cast<T*>(o);
				if (device != o)
					Object::Release(device);
			};

		if (device)
			Object::AddRef(reinterpret_cast<Object*>(device));

		return object;
	}

	// Hands a newly created object out as riid, the creation reference is dropped
	HRESULT Return(Object* object, REFIID riid, void** out)
	{
		HRESULT hr = out ? Object::QueryInterface(object, riid, out) : S_FALSE;
		Object::Release(object);
		return hr;
	}

	template <class T> T* As(void* object) { return static_cast<T*>(reinterpret_cast<Object*>(object)); }

	struct CommandList;
	struct Resource;
	struct Heap;

	// Save only immutable Vulkan handles and a copy of the constants. Descriptor tables
	// can be rebound/overwritten between D3D12 calls. Never retain a pointer into them.
	struct DispatchInfo
	{
		VkPipeline pipeline;
		VkPipelineLayout layout;
		VkDescriptorSet set;
		UINT x, y, z;
		VkBuffer indirect = VK_NULL_HANDLE; // where its groups are instead, x bytes in
	};
	// A kernel of a module of its own, as vkd3d-proton makes them for NVAPI's calls
	struct CudaKernel
	{
		VkCuModuleNVX module = VK_NULL_HANDLE;
		VkCuFunctionNVX function = VK_NULL_HANDLE;
		uint32_t threads = 0;
	};
	struct Recorded
	{
		DispatchInfo info;
		uint32_t count;
		uint32_t words[51];
		bool own = false, waited = false; // the port's, and a barrier was asked for after it
		const CudaKernel* cuda = nullptr; // a launch of it instead, of info.x by info.y blocks, with its arguments in words
	};

	struct Device : Object
	{
		static inline const IID Iids[] = { __uuidof(IUnknown), __uuidof(ID3D12Object), __uuidof(ID3D12Device),
			__uuidof(ID3D12Device1) };
		static void** VTable();

		Vk vk;
		VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
		VkDevice handle = VK_NULL_HANDLE;
		VkPhysicalDeviceProperties properties{};
		VkPhysicalDeviceMemoryProperties memoryProperties{};
		LUID luid{};
		bool integerDotProduct = false;
		bool opticalSupported = false, fastWarpSupported = false; // TunedOptical.inl and TunedWarp.inl
		bool wideSubgroups = false; // of 32 threads or more, and with sums over them
		uint32_t compositionThreads = 0; // of the subgroups to ask for in the compositions, 0 as the driver chooses
		// The bits of XeFG's output (D3D12OnVk::ExpectOutput), 0 if not known: it creates its shaders for all of them
		uint32_t outputBits = 0;
		CommandList* opticalOwner = nullptr; // only on the recording thread, never across evaluations
		VkPipelineCache pipelineCache = VK_NULL_HANDLE;

		// Raw and structured SRVs can be storage buffers when any 4-byte aligned range can be bound as one
		bool storageBuffers = false;
		bool vulkanMemoryModel = false; // assumed enabled, DXIL shaders using Device scope are translated to it
		bool cooperativeMatrices = false; // see D3D12OnVk::CooperativeMatrices
		D3D12OnVk::DotSupport dots;       // see D3D12OnVk::IntegerDotProducts and DotSubgroupSize
		bool llpc = false;                // see D3D12OnVk::Llpc
		bool fuseDots = false;          // see FuseDotAccumulate
		bool depthColorCopies = false;  // see DeviceInfo::depthColorCopies
		bool halfFloats = false;        // see D3D12OnVk::HalfFloats
		bool cudaKernels = false;       // see D3D12OnVk::CudaKernels

		// The game's command buffer of the evaluation in progress. XeFG's own command lists record into it instead of
		// being submitted, a game's queues are only safe to use from the game
		VkCommandBuffer current = VK_NULL_HANDLE;

		std::mutex mutex;

		// Fake GPU addresses of the buffers, for constant buffer views
		std::map<uint64_t, Resource*> addresses;
		uint64_t nextAddress = 1ull << 40;

		// Images away from their owner's layout, see Resource::ownerLayout
		std::vector<Resource*> borrowed;

		// What the commands recorded since the last barrier wrote (VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT),
		// which the next one makes available, see Barrier
		std::atomic<VkAccessFlags> unflushed = 0;
		TunedWaits waits; // only on the recording thread, as opticalOwner
		// The command buffer whose last command is the FullBarrier after a launch (LaunchCudaKernel), null once anything else is recorded
		VkCommandBuffer launched = VK_NULL_HANDLE;

		// The grid the motion vectors are splatted to (D3D12OnVk::MotionGrid), 0 outside XeFG's evaluations. Only on the recording
		// thread too
		struct
		{
			uint32_t width = 0, height = 0;
		} grid;

		uint64_t uiPair = 0; // D3D12OnVk::CleanUi
		Resource* uiBare[2]{}; // and the older and the newer frame without interface, null without both

		// Sharper motion: a composition that was to be the sharper one by quads couldn't be (SharpComposition)
		bool sharpFailed = false;
		// Or never is: FakeMichau's pass does it (CreateDevice)
		bool sharpAlone = false;
		bool vkd3d = false; // DeviceInfo's
		bool shortIntegers = false; // D3D12OnVk::ShortIntegers
		uint32_t withoutOptical = 0; // XeFG's compositions in a row with "Optical warp in composition" on

		// Faster splat (TunedSplat.inl): the buffer the motion map last read XeFG's splat from, and how much of it, whether all of it
		// that a splat by columns needs is clear, and the one that has a splat by columns in place of XeFG's (xefg, what it recorded)
		struct Columns
		{
			static constexpr uint32_t MostUndone = 8;

			bool on = false, clear = false;
			bool mapped = false; // the last warp went by the motion map, up to the composition: the next one should too
			// The same of FakeMichau's (D3D12OnVk::ColumnsForMap), which the sharp blend in a pass of its own goes by. Also read while the inputs
			// are captured
			std::atomic_bool sharpMapped = false;
			bool reading = false; // the next dispatch is his motion map's, which knows the splat by columns
			Resource* buffer = nullptr;
			VkDeviceSize offset = 0, range = 0;
			Resource* splatted = nullptr;
			uint32_t width = 0, height = 0;
			uint32_t undone = 0; // times in a row that XeFG's had to run after all
			Recorded xefg;

			static VkDeviceSize Bytes(uint32_t w, uint32_t h) { return VkDeviceSize(w + 1) * h * 8; }
		} columns;

		// Images that still need their transition out of VK_IMAGE_LAYOUT_UNDEFINED, done by the next recorded command
		std::vector<std::pair<VkImage, VkImageAspectFlags>> uninitialized;

		// Committed buffers of device memory that still need their zeros, which D3D12 promises and Vulkan memory doesn't
		// have: filled by the next recorded command
		std::vector<Resource*> unfilled;

		// Descriptor sets come from a ring of pool groups, a group is reset when the ring comes back to it.
		// ponytail: assumes 64 command list recordings are enough for the GPU to be done with a group, like
		// DeferredDestroy's evaluation count
		static constexpr uint32_t PoolRing = 64;
		std::vector<VkDescriptorPool> pools[PoolRing];
		uint32_t poolSlot = 0;
		size_t poolNext = 0;

		// What XeFG's own command lists used, XeFG releases it once their fence says done but the GPU only runs them
		// with the game's command buffer. Released with the pool group
		std::vector<Object*> held[PoolRing];

		~Device();

		uint32_t MemoryType(D3D12_HEAP_TYPE type, uint32_t allowed) const;
		VkDeviceMemory Allocate(VkDeviceSize size, D3D12_HEAP_TYPE type, uint32_t allowed, uint8_t** mapped);
		void NextPoolSlot();
		VkDescriptorSet AllocateSet(VkDescriptorSetLayout layout);
		Resource* FindAddress(uint64_t address, uint64_t& offset);
	};

	uint32_t Device::MemoryType(D3D12_HEAP_TYPE type, uint32_t allowed) const
	{
		constexpr VkMemoryPropertyFlags HostVisible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

		// Readback prefers cached memory, but takes any host visible memory
		const VkMemoryPropertyFlags wanted[] = {
			type == D3D12_HEAP_TYPE_DEFAULT ? (VkMemoryPropertyFlags)VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
			: type == D3D12_HEAP_TYPE_UPLOAD ? HostVisible : HostVisible | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
			type == D3D12_HEAP_TYPE_DEFAULT ? (VkMemoryPropertyFlags)VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT : HostVisible,
		};

		for (VkMemoryPropertyFlags flags : wanted)
		{
			for (uint32_t i = 0; i < memoryProperties.memoryTypeCount; i++)
			{
				if ((allowed & (1u << i)) && (memoryProperties.memoryTypes[i].propertyFlags & flags) == flags)
					return i;
			}
		}

		return UINT32_MAX;
	}

	VkDeviceMemory Device::Allocate(VkDeviceSize size, D3D12_HEAP_TYPE type, uint32_t allowed, uint8_t** mapped)
	{
		// Buffers whose addresses CUDA kernels get are only bound to memory allocated for that
		VkMemoryAllocateFlagsInfo flags{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr,
			VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT };
		VkMemoryAllocateInfo info{ VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, cudaKernels ? &flags : nullptr, size,
			MemoryType(type, allowed) };
		VkDeviceMemory memory = VK_NULL_HANDLE;

		if (info.memoryTypeIndex == UINT32_MAX || vk.vkAllocateMemory(handle, &info, nullptr, &memory) != VK_SUCCESS)
		{
			Log::Error("D3D12OnVk: can't allocate {} bytes of heap type {}", size, (int)type);
			return VK_NULL_HANDLE;
		}

		*mapped = nullptr;
		if (type != D3D12_HEAP_TYPE_DEFAULT)
			vk.vkMapMemory(handle, memory, 0, VK_WHOLE_SIZE, 0, reinterpret_cast<void**>(mapped));

		return memory;
	}

	void Device::NextPoolSlot()
	{
		std::vector<Object*> release;
		{
			std::scoped_lock lock(mutex);
			poolSlot = (poolSlot + 1) % PoolRing;
			poolNext = 0;

			for (VkDescriptorPool pool : pools[poolSlot])
				vk.vkResetDescriptorPool(handle, pool, 0);

			release.swap(held[poolSlot]);
		}

		// Outside the lock, destructors take it
		for (Object* object : release)
			Object::Release(object);
	}

	VkDescriptorSet Device::AllocateSet(VkDescriptorSetLayout layout)
	{
		std::scoped_lock lock(mutex);
		auto& group = pools[poolSlot];
		VkResult result = VK_SUCCESS;

		for (;; poolNext++)
		{
			const bool added = poolNext == group.size();
			if (added)
			{
				const VkDescriptorPoolSize sizes[] = {
					{ VK_DESCRIPTOR_TYPE_SAMPLER, 256 },
					{ VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2048 },
					{ VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1024 },
					{ VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 512 },
					{ VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 512 },
					{ VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 512 },
					{ VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1024 },
				};

				VkDescriptorPoolCreateInfo info{ VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO };
				info.maxSets = 256;
				info.poolSizeCount = (uint32_t)std::size(sizes);
				info.pPoolSizes = sizes;

				VkDescriptorPool pool = VK_NULL_HANDLE;
				if (result = vk.vkCreateDescriptorPool(handle, &info, nullptr, &pool); result != VK_SUCCESS)
					break;

				group.push_back(pool);
			}

			VkDescriptorSetAllocateInfo info{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, group[poolNext], 1,
				&layout };
			VkDescriptorSet set = VK_NULL_HANDLE;
			result = vk.vkAllocateDescriptorSets(handle, &info, &set);
			if (result == VK_SUCCESS)
				return set;
			// Only a pool that is full makes room for the next one
			if (added || (result != VK_ERROR_OUT_OF_POOL_MEMORY && result != VK_ERROR_FRAGMENTED_POOL))
				break;
		}

		static std::atomic_bool logged = false;
		if (!logged.exchange(true))
			Log::Error("D3D12OnVk: no descriptor set, Vulkan error {}. What needs one isn't recorded", (int)result);
		return VK_NULL_HANDLE;
	}

	void DropCapture(const Device* device); // TunedCapture.inl

	Device::~Device()
	{
		DropCapture(this);
		for (auto& group : pools)
		{
			for (VkDescriptorPool pool : group)
				vk.vkDestroyDescriptorPool(handle, pool, nullptr);
		}

		vk.vkDestroyPipelineCache(handle, pipelineCache, nullptr);
	}

	// Heaps
	struct Heap : Object
	{
		static inline const IID Iids[] = { __uuidof(IUnknown), __uuidof(ID3D12Object), __uuidof(ID3D12DeviceChild),
			__uuidof(ID3D12Pageable), __uuidof(ID3D12Heap) };
		static void** VTable();

		D3D12_HEAP_DESC desc{};
		VkDeviceMemory memory = VK_NULL_HANDLE;
		uint8_t* mapped = nullptr;

		~Heap() { device->vk.vkFreeMemory(device->handle, memory, nullptr); }
	};

	void** Heap::VTable()
	{
		static void** vtable = BuildVTable("ID3D12Heap", D3D12Vtables::HeapMethods, CommonMethods, {});
		return vtable;
	}

	D3D12_HEAP_TYPE HeapType(const D3D12_HEAP_PROPERTIES& properties)
	{
		if (properties.Type != D3D12_HEAP_TYPE_CUSTOM)
			return properties.Type;

		switch (properties.CPUPageProperty)
		{
		case D3D12_CPU_PAGE_PROPERTY_WRITE_BACK:
			return D3D12_HEAP_TYPE_READBACK;
		case D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE:
			return D3D12_HEAP_TYPE_UPLOAD;
		default:
			return D3D12_HEAP_TYPE_DEFAULT;
		}
	}

	// Resources
	struct ViewKey
	{
		VkImageViewType type;
		VkFormat format;
		uint32_t baseMip, mips, baseLayer, layers;
		VkComponentMapping components;

		auto operator<=>(const ViewKey& o) const { return memcmp(this, &o, sizeof(*this)) <=> 0; }
		bool operator==(const ViewKey& o) const { return memcmp(this, &o, sizeof(*this)) == 0; }
	};

	struct Resource : Object
	{
		static inline const IID Iids[] = { __uuidof(IUnknown), __uuidof(ID3D12Object), __uuidof(ID3D12DeviceChild),
			__uuidof(ID3D12Pageable), __uuidof(ID3D12Resource) };
		static void** VTable();

		D3D12_RESOURCE_DESC desc{};

		VkBuffer buffer = VK_NULL_HANDLE;
		VkImage image = VK_NULL_HANDLE;
		const Format* format = nullptr;
		uint32_t mips = 1, layers = 1;

		VkDeviceMemory memory = VK_NULL_HANDLE; // committed resources
		Heap* heap = nullptr;                   // placed resources
		VkDeviceSize heapOffset = 0, heapSize = 0;
		uint8_t* mapped = nullptr;
		uint64_t address = 0;
		uint64_t kernelAddress = 0; // see D3D12OnVk::KernelAddress, asked for once

		// Images the caller owns, their layout follows the barriers
		bool external = false;
		VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL;

		// Images of an owner with layouts of its own per D3D12 state: the first barrier takes the image from the
		// owner's layout of the state before, RestoreLayouts returns it in the one of the state it was left in
		std::function<VkImageLayout(D3D12_RESOURCE_STATES)> ownerLayout;
		D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON;
		bool borrowed = false;

		std::map<ViewKey, VkImageView> imageViews;
		std::map<std::tuple<VkFormat, VkDeviceSize, VkDeviceSize>, VkBufferView> bufferViews;

		// Depth to color copies go through this buffer
		VkBuffer bounce = VK_NULL_HANDLE;
		VkDeviceMemory bounceMemory = VK_NULL_HANDLE;

		~Resource();

		VkImageView ImageView(const ViewKey& key);
		VkBufferView BufferView(VkFormat format, VkDeviceSize offset, VkDeviceSize range);
		VkImageSubresourceLayers Subresource(uint32_t index) const;

		static HRESULT STDMETHODCALLTYPE Map(Resource* self, UINT, const D3D12_RANGE*, void** data)
		{
			if (!self->mapped)
				return E_INVALIDARG;

			if (data)
				*data = self->mapped;

			return S_OK;
		}

		static void STDMETHODCALLTYPE Unmap(Resource*, UINT, const D3D12_RANGE*) {}

		static D3D12_RESOURCE_DESC* STDMETHODCALLTYPE GetDesc(Resource* self, D3D12_RESOURCE_DESC* desc)
		{
			*desc = self->desc;
			return desc;
		}

		static D3D12_GPU_VIRTUAL_ADDRESS STDMETHODCALLTYPE GetGPUVirtualAddress(Resource* self) { return self->address; }
	};

	void** Resource::VTable()
	{
		static void** vtable = BuildVTable("ID3D12Resource", D3D12Vtables::ResourceMethods, CommonMethods,
			{ METHOD(Resource, Map), METHOD(Resource, Unmap), METHOD(Resource, GetDesc),
				METHOD(Resource, GetGPUVirtualAddress) });
		return vtable;
	}

	Resource::~Resource()
	{
		auto& vk = device->vk;
		VkDevice handle = device->handle;

		for (auto& [key, view] : imageViews)
			vk.vkDestroyImageView(handle, view, nullptr);

		for (auto& [key, view] : bufferViews)
			vk.vkDestroyBufferView(handle, view, nullptr);

		{
			std::scoped_lock lock(device->mutex);
			if (address)
				device->addresses.erase(address);

			std::erase_if(device->uninitialized, [this](auto& pending) { return pending.first == image; });
			std::erase(device->unfilled, this);
			if (device->columns.buffer == this)
				device->columns.buffer = nullptr;
			if (device->columns.splatted == this)
				device->columns.splatted = nullptr;
		}

		vk.vkDestroyBuffer(handle, bounce, nullptr);
		vk.vkFreeMemory(handle, bounceMemory, nullptr);

		if (!external)
		{
			vk.vkDestroyBuffer(handle, buffer, nullptr);
			vk.vkDestroyImage(handle, image, nullptr);
		}

		vk.vkFreeMemory(handle, memory, nullptr);

		if (heap)
			Object::Release(heap);
	}

	VkImageView Resource::ImageView(const ViewKey& key)
	{
		std::scoped_lock lock(device->mutex);
		if (auto it = imageViews.find(key); it != imageViews.end())
			return it->second;

		VkImageViewCreateInfo info{ VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO };
		info.image = image;
		info.viewType = key.type;
		info.format = key.format;
		info.components = key.components;
		VkImageAspectFlags aspect = IsDepth(key.format) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
		info.subresourceRange = { aspect, key.baseMip, key.mips, key.baseLayer, key.layers };

		VkImageView view = VK_NULL_HANDLE;
		if (device->vk.vkCreateImageView(device->handle, &info, nullptr, &view) != VK_SUCCESS)
			Log::Error("D3D12OnVk: can't create an image view of format {}", (int)key.format);

		return imageViews[key] = view;
	}

	VkBufferView Resource::BufferView(VkFormat viewFormat, VkDeviceSize offset, VkDeviceSize range)
	{
		std::scoped_lock lock(device->mutex);
		auto key = std::make_tuple(viewFormat, offset, range);
		if (auto it = bufferViews.find(key); it != bufferViews.end())
			return it->second;

		VkBufferViewCreateInfo info{ VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, nullptr, 0, buffer, viewFormat, offset, range };
		VkBufferView view = VK_NULL_HANDLE;
		if (device->vk.vkCreateBufferView(device->handle, &info, nullptr, &view) != VK_SUCCESS)
			Log::Error("D3D12OnVk: can't create a buffer view of format {}", (int)viewFormat);

		return bufferViews[key] = view;
	}

	VkImageSubresourceLayers Resource::Subresource(uint32_t index) const
	{
		return { Aspect(format->vk), index % mips, (index / mips) % layers, 1 };
	}

	Resource* Device::FindAddress(uint64_t gpuAddress, uint64_t& offset)
	{
		std::scoped_lock lock(mutex);
		auto it = addresses.upper_bound(gpuAddress);
		if (it == addresses.begin())
			return nullptr;

		--it;
		offset = gpuAddress - it->first;
		return offset < it->second->desc.Width ? it->second : nullptr;
	}

	VkBufferCreateInfo BufferCreateInfo(const Device* device, const D3D12_RESOURCE_DESC& desc)
	{
		VkBufferCreateInfo info{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
		info.size = desc.Width;
		info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
			VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT |
			VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
		// Any buffer may be one a CUDA kernel is given the address of
		if (device->cudaKernels)
			info.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
		return info;
	}

	uint32_t MipCount(const D3D12_RESOURCE_DESC& desc)
	{
		if (desc.MipLevels)
			return desc.MipLevels;

		uint64_t size = std::max<uint64_t>({ desc.Width, desc.Height,
			desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? desc.DepthOrArraySize : 1u });
		uint32_t mips = 1;
		while (size >>= 1)
			mips++;

		return mips;
	}

	VkImageCreateInfo ImageCreateInfo(const D3D12_RESOURCE_DESC& desc, const Format* format)
	{
		const bool is3d = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;

		VkImageCreateInfo info{ VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO };
		info.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
		info.imageType = is3d ? VK_IMAGE_TYPE_3D
			: desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D ? VK_IMAGE_TYPE_1D : VK_IMAGE_TYPE_2D;
		info.format = format->vk;
		info.extent = { (uint32_t)desc.Width, desc.Height, is3d ? desc.DepthOrArraySize : 1u };
		info.mipLevels = MipCount(desc);
		info.arrayLayers = is3d ? 1u : desc.DepthOrArraySize;
		info.samples = VK_SAMPLE_COUNT_1_BIT;
		info.tiling = VK_IMAGE_TILING_OPTIMAL;
		info.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;

		if (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
		{
			info.usage |= VK_IMAGE_USAGE_STORAGE_BIT;
			info.flags |= VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
		}

		if (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)
			info.usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;

		if (desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
			info.usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;

		return info;
	}

	// Creates the buffer or image of desc, without memory
	Resource* CreateResource(Device* device, const D3D12_RESOURCE_DESC& desc, VkMemoryRequirements& reqs)
	{
		auto& vk = device->vk;
		auto resource = New<Resource>(device);
		resource->desc = desc;

		if (desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER)
		{
			auto info = BufferCreateInfo(device, desc);
			if (vk.vkCreateBuffer(device->handle, &info, nullptr, &resource->buffer) != VK_SUCCESS)
			{
				Object::Release(resource);
				return nullptr;
			}

			vk.vkGetBufferMemoryRequirements(device->handle, resource->buffer, &reqs);

			std::scoped_lock lock(device->mutex);
			resource->address = device->nextAddress;
			device->nextAddress += (desc.Width + 0xFFFF) & ~0xFFFFull;
			device->addresses[resource->address] = resource;
			return resource;
		}

		resource->format = ResourceFormat(desc);
		if (!resource->format)
		{
			Object::Release(resource);
			return nullptr;
		}

		auto info = ImageCreateInfo(desc, resource->format);
		resource->mips = info.mipLevels;
		resource->layers = info.arrayLayers;
		resource->desc.MipLevels = (UINT16)info.mipLevels;

		if (vk.vkCreateImage(device->handle, &info, nullptr, &resource->image) != VK_SUCCESS)
		{
			Log::Error("D3D12OnVk: can't create a {}x{} image of format {}", desc.Width, desc.Height, (int)desc.Format);
			Object::Release(resource);
			return nullptr;
		}

		vk.vkGetImageMemoryRequirements(device->handle, resource->image, &reqs);

		std::scoped_lock lock(device->mutex);
		device->uninitialized.emplace_back(resource->image, Aspect(resource->format->vk));
		return resource;
	}

	bool BindMemory(Resource* resource, VkDeviceMemory memory, VkDeviceSize offset)
	{
		auto& vk = resource->device->vk;
		VkDevice handle = resource->device->handle;
		return (resource->buffer ? vk.vkBindBufferMemory(handle, resource->buffer, memory, offset)
			: vk.vkBindImageMemory(handle, resource->image, memory, offset)) == VK_SUCCESS;
	}

	// Descriptors, the CPU and GPU handles both point at them
	struct Descriptor
	{
		enum Kind : uint32_t
		{
			Empty,
			Image,
			TexelBuffer,
			Buffer,
		} kind = Empty;

		VkImageView imageView = VK_NULL_HANDLE;
		ViewKey key{};
		VkBufferView bufferView = VK_NULL_HANDLE;
		VkDescriptorBufferInfo buffer{};
		Resource* resource = nullptr;
	};

	struct DescriptorHeap : Object
	{
		static inline const IID Iids[] = { __uuidof(IUnknown), __uuidof(ID3D12Object), __uuidof(ID3D12DeviceChild),
			__uuidof(ID3D12Pageable), __uuidof(ID3D12DescriptorHeap) };
		static void** VTable();

		std::vector<Descriptor> descriptors;

		static D3D12_CPU_DESCRIPTOR_HANDLE* STDMETHODCALLTYPE GetCPUDescriptorHandleForHeapStart(DescriptorHeap* self,
			D3D12_CPU_DESCRIPTOR_HANDLE* handle)
		{
			handle->ptr = reinterpret_cast<SIZE_T>(self->descriptors.data());
			return handle;
		}

		static D3D12_GPU_DESCRIPTOR_HANDLE* STDMETHODCALLTYPE GetGPUDescriptorHandleForHeapStart(DescriptorHeap* self,
			D3D12_GPU_DESCRIPTOR_HANDLE* handle)
		{
			handle->ptr = reinterpret_cast<UINT64>(self->descriptors.data());
			return handle;
		}
	};

	void** DescriptorHeap::VTable()
	{
		static void** vtable = BuildVTable("ID3D12DescriptorHeap", D3D12Vtables::DescriptorHeapMethods, CommonMethods,
			{ METHOD(DescriptorHeap, GetCPUDescriptorHandleForHeapStart),
				METHOD(DescriptorHeap, GetGPUDescriptorHandleForHeapStart) });
		return vtable;
	}

	Descriptor& DescriptorAt(SIZE_T handle) { return *reinterpret_cast<Descriptor*>(handle); }

	VkComponentSwizzle Swizzle(UINT mapping, int component)
	{
		switch (D3D12_DECODE_SHADER_4_COMPONENT_MAPPING(component, mapping))
		{
		case D3D12_SHADER_COMPONENT_MAPPING_FROM_MEMORY_COMPONENT_0:
			return VK_COMPONENT_SWIZZLE_R;
		case D3D12_SHADER_COMPONENT_MAPPING_FROM_MEMORY_COMPONENT_1:
			return VK_COMPONENT_SWIZZLE_G;
		case D3D12_SHADER_COMPONENT_MAPPING_FROM_MEMORY_COMPONENT_2:
			return VK_COMPONENT_SWIZZLE_B;
		case D3D12_SHADER_COMPONENT_MAPPING_FROM_MEMORY_COMPONENT_3:
			return VK_COMPONENT_SWIZZLE_A;
		case D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_0:
			return VK_COMPONENT_SWIZZLE_ZERO;
		default:
			return VK_COMPONENT_SWIZZLE_ONE;
		}
	}

	// Raw and structured buffers are R32_UINT texel buffers, dxil-spirv indexes them in words
	void BufferDescriptor(Descriptor& d, Resource* r, DXGI_FORMAT viewFormat, UINT64 first, UINT count, UINT stride, bool raw)
	{
		const Format* format = viewFormat == DXGI_FORMAT_UNKNOWN || raw ? FindFormat(DXGI_FORMAT_R32_UINT) : FindFormat(viewFormat);
		if (!format)
			return;

		uint64_t elementSize = stride ? stride : raw ? 4 : format->bytes;
		d.kind = Descriptor::TexelBuffer;
		d.bufferView = r->BufferView(format->vk, first * elementSize, count * elementSize);

		// Raw and structured SRVs bound as storage buffers address the same range
		d.buffer = { r->buffer, first * elementSize, count * elementSize };
	}

	// Root signatures
	struct RootParameter
	{
		struct Range
		{
			D3D12_DESCRIPTOR_RANGE_TYPE type;
			uint32_t count, base, space, offset;
		};

		D3D12_ROOT_PARAMETER_TYPE type;
		std::vector<Range> ranges;
		uint32_t space = 0, reg = 0;        // root constants and root descriptors
		uint32_t words = 0, wordOffset = 0; // root constants

		// A buffer bound by its GPU address instead of through a table
		bool IsRootDescriptor() const
		{
			return type == D3D12_ROOT_PARAMETER_TYPE_CBV || type == D3D12_ROOT_PARAMETER_TYPE_SRV ||
				type == D3D12_ROOT_PARAMETER_TYPE_UAV;
		}
	};

	struct StaticSampler
	{
		uint32_t space, reg;
		VkSampler sampler;
		VkSampler edge; // the same one, but past the image's edges it repeats them (PrepareMap, TunedWarp.inl)
	};

	struct RootSignature : Object
	{
		static inline const IID Iids[] = { __uuidof(IUnknown), __uuidof(ID3D12Object), __uuidof(ID3D12DeviceChild),
			__uuidof(ID3D12RootSignature) };
		static void** VTable();

		std::vector<RootParameter> parameters;
		std::vector<StaticSampler> samplers;
		uint32_t rootWords = 0;

		~RootSignature()
		{
			for (auto& sampler : samplers)
			{
				device->vk.vkDestroySampler(device->handle, sampler.sampler, nullptr);
				device->vk.vkDestroySampler(device->handle, sampler.edge, nullptr);
			}
		}

		// The root parameter and table offset holding register reg of space (offset 0 for a root descriptor)
		bool Locate(D3D12_DESCRIPTOR_RANGE_TYPE type, uint32_t space, uint32_t reg, uint32_t& parameter,
			uint32_t& offset) const
		{
			const auto rootType = type == D3D12_DESCRIPTOR_RANGE_TYPE_SRV ? D3D12_ROOT_PARAMETER_TYPE_SRV
				: type == D3D12_DESCRIPTOR_RANGE_TYPE_UAV ? D3D12_ROOT_PARAMETER_TYPE_UAV : D3D12_ROOT_PARAMETER_TYPE_CBV;

			for (uint32_t p = 0; p < parameters.size(); p++)
			{
				if (parameters[p].type == rootType && type != D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER &&
					parameters[p].space == space && parameters[p].reg == reg)
				{
					parameter = p;
					offset = 0;
					return true;
				}

				for (auto& range : parameters[p].ranges)
				{
					if (range.type == type && range.space == space && reg >= range.base &&
						(range.count == UINT_MAX || reg - range.base < range.count))
					{
						parameter = p;
						offset = range.offset + (reg - range.base);
						return true;
					}
				}
			}

			return false;
		}
	};

	void** RootSignature::VTable()
	{
		static void** vtable = BuildVTable("ID3D12RootSignature", D3D12Vtables::RootSignatureMethods, CommonMethods, {});
		return vtable;
	}

	VkSampler CreateSampler(Device* device, const D3D12_STATIC_SAMPLER_DESC& desc)
	{
		auto filter = [](D3D12_FILTER_TYPE type) { return type == D3D12_FILTER_TYPE_LINEAR ? VK_FILTER_LINEAR : VK_FILTER_NEAREST; };
		auto address = [](D3D12_TEXTURE_ADDRESS_MODE mode)
			{
				switch (mode)
				{
				case D3D12_TEXTURE_ADDRESS_MODE_WRAP:
					return VK_SAMPLER_ADDRESS_MODE_REPEAT;
				case D3D12_TEXTURE_ADDRESS_MODE_MIRROR:
					return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
				case D3D12_TEXTURE_ADDRESS_MODE_BORDER:
					return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
				case D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE:
					return VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
				default:
					return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
				}
			};

		if (D3D12_DECODE_FILTER_REDUCTION(desc.Filter) >= D3D12_FILTER_REDUCTION_TYPE_MINIMUM)
			Log::Warn("D3D12OnVk: min/max sampler reduction isn't supported");

		VkSamplerCreateInfo info{ VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO };
		info.magFilter = filter(D3D12_DECODE_MAG_FILTER(desc.Filter));
		info.minFilter = filter(D3D12_DECODE_MIN_FILTER(desc.Filter));
		info.mipmapMode = D3D12_DECODE_MIP_FILTER(desc.Filter) == D3D12_FILTER_TYPE_LINEAR
			? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
		info.addressModeU = address(desc.AddressU);
		info.addressModeV = address(desc.AddressV);
		info.addressModeW = address(desc.AddressW);
		info.mipLodBias = desc.MipLODBias;
		info.compareEnable = D3D12_DECODE_IS_COMPARISON_FILTER(desc.Filter);
		info.compareOp = info.compareEnable ? (VkCompareOp)(desc.ComparisonFunc - 1) : VK_COMPARE_OP_NEVER;
		info.minLod = desc.MinLOD;
		info.maxLod = desc.MaxLOD >= D3D12_FLOAT32_MAX ? VK_LOD_CLAMP_NONE : desc.MaxLOD;
		info.borderColor = desc.BorderColor == D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE ? VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE
			: desc.BorderColor == D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK ? VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK
			: VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;

		// ponytail: anisotropy needs a device feature the game may not have enabled, linear filtering instead
		VkSampler sampler = VK_NULL_HANDLE;
		device->vk.vkCreateSampler(device->handle, &info, nullptr, &sampler);
		return sampler;
	}

	// Pipelines
	enum class IntegerSign : uint8_t
	{
		None,
		Unsigned,
		Signed,
	};

	// The integer format of the other signedness with the same components, else format itself
	VkFormat WithSign(VkFormat format, IntegerSign sign)
	{
		constexpr std::pair<VkFormat, VkFormat> Pairs[] = {
			{ VK_FORMAT_R8_UINT, VK_FORMAT_R8_SINT },
			{ VK_FORMAT_R8G8_UINT, VK_FORMAT_R8G8_SINT },
			{ VK_FORMAT_R8G8B8A8_UINT, VK_FORMAT_R8G8B8A8_SINT },
			{ VK_FORMAT_R16_UINT, VK_FORMAT_R16_SINT },
			{ VK_FORMAT_R16G16_UINT, VK_FORMAT_R16G16_SINT },
			{ VK_FORMAT_R16G16B16A16_UINT, VK_FORMAT_R16G16B16A16_SINT },
			{ VK_FORMAT_R32_UINT, VK_FORMAT_R32_SINT },
			{ VK_FORMAT_R32G32_UINT, VK_FORMAT_R32G32_SINT },
			{ VK_FORMAT_R32G32B32A32_UINT, VK_FORMAT_R32G32B32A32_SINT },
		};

		for (auto [u, s] : Pairs)
		{
			if (format == u || format == s)
				return sign == IntegerSign::Unsigned ? u : sign == IntegerSign::Signed ? s : format;
		}

		return format;
	}

	struct Binding
	{
		uint32_t binding;
		VkDescriptorType type;
		uint32_t count;
		uint32_t parameter, offset; // where in the root signature's tables the descriptors are
		VkSampler sampler;          // static samplers
		VkImageViewType viewType;   // what the shader declared, D3D12 lets a 2D view stand in for a 2D array
		IntegerSign sign = IntegerSign::None; // of a sampled image's components, as the shader declared them
		bool write = true;                    // may be written, false for what is only read
	};

	struct PipelineState : Object
	{
		static inline const IID Iids[] = { __uuidof(IUnknown), __uuidof(ID3D12Object), __uuidof(ID3D12DeviceChild),
			__uuidof(ID3D12Pageable), __uuidof(ID3D12PipelineState) };
		static void** VTable();

		bool own = false;
		uint32_t size = 0; // of XeFG's DXIL
		VkPipeline optical = VK_NULL_HANDLE;
		VkPipeline fast = VK_NULL_HANDLE, fastOptical = VK_NULL_HANDLE; // the rewritten warp (TunedWarp.inl), pipeline's and optical's
		VkPipelineLayout opticalLayout = VK_NULL_HANDLE;
		VkDescriptorSetLayout opticalSet = VK_NULL_HANDLE;
		// The rewritten warp by the motion map: the map's dispatch, the warp for SDR and HDR colors, their layout and the map's
		// images. And the composition that goes with them, by quads or, for all its modes, by pixels
		VkPipeline motionMap = VK_NULL_HANDLE, mapWarp = VK_NULL_HANDLE, mapWarpHdr = VK_NULL_HANDLE;
		VkPipeline mapComposition = VK_NULL_HANDLE, quadComposition = VK_NULL_HANDLE;
		VkPipeline sharpComposition = VK_NULL_HANDLE, sharpColumns = VK_NULL_HANDLE; // quadComposition with Sharper motion, by the splat's layout
		VkPipeline sharpFull[2]{}; // and with motion vectors of the output's size
		VkPipeline sharpHudless[2]{}, sharpFullHudless[2]{}; // and that add the game's interface: TunedMap::AddedInterface
		// Cleaner UI: the pass that finds the interface, and the five compositions by quads for the tiles without any, by a list of them
		// (shaders/tuned/TunedHudLists.glsl). The first's image for this pair of real frames and for the one before, and the pair that the
		// current one is of. And the tiles with interface
		VkPipeline hudMask = VK_NULL_HANDLE;
		VkPipeline quadList = VK_NULL_HANDLE, sharpList = VK_NULL_HANDLE, sharpColumnsList = VK_NULL_HANDLE, sharpFullList[2]{};
		// The interface apart from the scene: the pass that finds where it can be, the one that lists those tiles, and the one that takes it
		// apart in them. Their images are of a pair as the mask is
		VkPipeline hudGrow = VK_NULL_HANDLE, hudNear = VK_NULL_HANDLE, hudLayer = VK_NULL_HANDLE;
		Resource* hudWides[2]{};
		Resource* hudLayers[2]{};
		Resource* hudWays[2]{};
		Resource* hudMasks[2]{};
		Resource* hudScenes = nullptr;
		Resource* hudTileMap = nullptr;
		// The real frames without the interface that those tell apart, made here as the game gives none (shaders/tuned/TunedHudMade.comp): the one that
		// copies a frame, the ones that take the interface off the newer one and off the older one, the one that finds the tiles where they
		// differ from the shown ones, and the composition that takes the scene from them. The last pass's images, and the lists of them all
		VkPipeline hudRaw = VK_NULL_HANDLE, hudMade[2]{}, hudBareMade = VK_NULL_HANDLE, quadMade = VK_NULL_HANDLE;
		Resource* hudMades[2]{};
		Resource* hudMadeTiles[2]{};
		Resource* hudMadeSmalls[2]{};
		Resource* hudMadeLists = nullptr;
		uint32_t hudCurrent = 0;
		uint64_t hudPair = 0;
		bool hudRemembered = false; // the last pair went on from the one before
		bool hudFailed = false;
		// The pass that tells how each tile of a generated frame is made, by those images or by the game's. Where the game gives images without
		// interface, these go in place of all of the others: the pass that finds the tiles where it differs from the shown one, and the
		// composition that takes the scene from it. The lists, the tiles of this pair and of the one before, what the first counts, where the
		// CPU reads it, and whether the image is of any use
		VkPipeline hudTilesBare = VK_NULL_HANDLE, hudBare = VK_NULL_HANDLE, quadBare = VK_NULL_HANDLE;
		// The composition of the tiles that have no interface but read from others with it, by the game's images and by the ones made here
		VkPipeline quadReads = VK_NULL_HANDLE, quadReadsMade = VK_NULL_HANDLE;
		// And for what the game draws in those images too, over the scene: the pass that finds it, and the compositions of the tiles with it, next to
		// interface or without any
		VkPipeline hudDrawn = VK_NULL_HANDLE, quadDrawn = VK_NULL_HANDLE, quadMarks = VK_NULL_HANDLE;
		VkPipeline hudShow = VK_NULL_HANDLE; // and "Show Cleaner UI detection"'s (ReadyHudShow)
		bool hudShowFailed = false;
		Resource* hudLists = nullptr;
		Resource* hudBareTiles[2]{};
		// And for the interface that goes from one place to another: the three passes that find how far (shaders/tuned/TunedHudSway.comp), and the
		// composition of its tiles. The interface of this pair's newer frame and of the one before's in small, and how far each tile's went
		VkPipeline swayCoarse = VK_NULL_HANDLE, swayFine = VK_NULL_HANDLE, swaySpread = VK_NULL_HANDLE, quadSway = VK_NULL_HANDLE;
		Resource* hudSmalls[2]{};
		Resource* hudSways[2]{};
		Resource* hudCounts = nullptr;
		uint32_t bareCurrent = 0;
		uint64_t barePair = 0;
		TunedMap::BareWatch bareWatch;
		VkPipelineLayout mapLayout = VK_NULL_HANDLE;
		VkDescriptorSetLayout mapSet = VK_NULL_HANDLE;
		// The splat by columns (TunedSplat.inl), of XeFG's splat, and the motion map that reads it, of the warp
		VkPipeline columnSplat = VK_NULL_HANDLE, columnMap = VK_NULL_HANDLE;
		VkPipelineLayout columnLayout = VK_NULL_HANDLE;
		VkDescriptorSetLayout columnSet = VK_NULL_HANDLE;
		VkSampler sampler = VK_NULL_HANDLE, edge = VK_NULL_HANDLE; // the warp's StaticSampler::sampler and edge, the root signature's as every static sampler
		Resource* maps[2]{};
		bool mapFailed = false;
		bool finalComposition = false; // XeFG's (6108B, 6032B)
		bool warp = false; // XeFG's warp (42068B and the ones for other outputs, depths and motion vectors)
		bool otherWarp = false; // one that TunedWarp.inl doesn't know
		bool splat = false; // XeFG's for inverted depth (4004B), which TunedSplat.inl knows
		// Of the warp or the composition. packed: for 8-bit outputs, where the fourth warp goes in the alphas of the other
		// three. normal: for depth that isn't inverted. full: for motion vectors of the output's size
		bool packed = false, normal = false, full = false;
		bool fastOwn = false; // fast and fastOptical go with mapLayout and a set of their own
		VkPipeline pipeline = VK_NULL_HANDLE;
		VkPipelineLayout layout = VK_NULL_HANDLE;
		VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
		std::vector<Binding> bindings;
		uint32_t rootWords = 0;
		std::vector<bool> rootDescriptors; // per root parameter: a buffer bound by its address

		bool HasOptical() const { return optical || (packed && fastOptical); }

		~PipelineState()
		{
			for (const auto variant : { optical, fast, fastOptical, motionMap, mapWarp, mapWarpHdr, mapComposition,
				quadComposition, sharpComposition, sharpColumns, sharpFull[0], sharpFull[1], sharpHudless[0], sharpHudless[1], sharpFullHudless[0], sharpFullHudless[1], columnSplat, columnMap,
				hudMask, quadList, sharpList, sharpColumnsList, sharpFullList[0], sharpFullList[1], hudGrow, hudNear, hudLayer,
				hudRaw, hudMade[0], hudMade[1], hudBareMade, quadMade, hudBare, hudTilesBare, quadBare, quadReads, quadReadsMade, hudDrawn, hudShow, quadDrawn, quadMarks, swayCoarse, swayFine, swaySpread, quadSway })
				if (variant)
					device->vk.vkDestroyPipeline(device->handle, variant, nullptr);
			for (const auto variant : { opticalLayout, mapLayout, columnLayout })
				if (variant)
					device->vk.vkDestroyPipelineLayout(device->handle, variant, nullptr);
			for (const auto variant : { opticalSet, mapSet, columnSet })
				if (variant)
					device->vk.vkDestroyDescriptorSetLayout(device->handle, variant, nullptr);
			for (Resource* map : maps)
				if (map)
					Object::Release(map);
			for (Resource* resource : { hudMasks[0], hudMasks[1], hudTileMap, hudLists, hudWides[0], hudWides[1], hudLayers[0], hudLayers[1],
				hudWays[0], hudWays[1], hudScenes, hudBareTiles[0], hudBareTiles[1], hudCounts, hudSmalls[0], hudSmalls[1], hudSways[0], hudSways[1],
				hudMades[0], hudMades[1], hudMadeTiles[0], hudMadeTiles[1], hudMadeSmalls[0], hudMadeSmalls[1], hudMadeLists })
				if (resource)
					Object::Release(resource);
			device->vk.vkDestroyPipeline(device->handle, pipeline, nullptr);
			device->vk.vkDestroyPipelineLayout(device->handle, layout, nullptr);
			device->vk.vkDestroyDescriptorSetLayout(device->handle, setLayout, nullptr);
		}
	};

	void** PipelineState::VTable()
	{
		static void** vtable = BuildVTable("ID3D12PipelineState", D3D12Vtables::PipelineStateMethods, CommonMethods, {});
		return vtable;
	}

	// State of one DXIL to SPIR-V translation, the remappers give every resource the next binding of set 0
	struct Translation
	{
		const RootSignature* rootSignature;
		bool storageBuffers; // raw and structured SRVs as storage buffers, else texel buffers
		std::vector<Binding> bindings;

		uint32_t Add(VkDescriptorType type, uint32_t count, uint32_t parameter, uint32_t offset,
			VkSampler sampler = VK_NULL_HANDLE, VkImageViewType viewType = VK_IMAGE_VIEW_TYPE_2D, bool write = false)
		{
			bindings.push_back({ (uint32_t)bindings.size(), type, count, parameter, offset, sampler, viewType });
			bindings.back().write = write;
			return bindings.back().binding;
		}

		bool Locate(D3D12_DESCRIPTOR_RANGE_TYPE type, const dxil_spv_d3d_binding& d3d, uint32_t& parameter,
			uint32_t& offset) const
		{
			// Declined, dxil-spirv then asks again for a single descriptor
			if (d3d.range_size == UINT_MAX)
				return false;

			if (!rootSignature->Locate(type, d3d.register_space, d3d.register_index, parameter, offset))
			{
				Log::Error("D3D12OnVk: register {} of space {} isn't in the root signature", d3d.register_index,
					d3d.register_space);
				return false;
			}

			return true;
		}
	};

	bool IsBuffer(dxil_spv_resource_kind kind)
	{
		return kind == DXIL_SPV_RESOURCE_KIND_RAW_BUFFER || kind == DXIL_SPV_RESOURCE_KIND_STRUCTURED_BUFFER;
	}

	VkImageViewType ViewType(dxil_spv_resource_kind kind)
	{
		switch (kind)
		{
		case DXIL_SPV_RESOURCE_KIND_TEXTURE_1D:
			return VK_IMAGE_VIEW_TYPE_1D;
		case DXIL_SPV_RESOURCE_KIND_TEXTURE_1D_ARRAY:
			return VK_IMAGE_VIEW_TYPE_1D_ARRAY;
		case DXIL_SPV_RESOURCE_KIND_TEXTURE_2D_ARRAY:
			return VK_IMAGE_VIEW_TYPE_2D_ARRAY;
		case DXIL_SPV_RESOURCE_KIND_TEXTURE_3D:
			return VK_IMAGE_VIEW_TYPE_3D;
		case DXIL_SPV_RESOURCE_KIND_TEXTURE_CUBE:
			return VK_IMAGE_VIEW_TYPE_CUBE;
		case DXIL_SPV_RESOURCE_KIND_TEXTURE_CUBE_ARRAY:
			return VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
		default:
			return VK_IMAGE_VIEW_TYPE_2D;
		}
	}

	dxil_spv_bool RemapSrv(void* userdata, const dxil_spv_d3d_binding* d3d, dxil_spv_srv_vulkan_binding* vulkan)
	{
		auto& t = *static_cast<Translation*>(userdata);
		uint32_t parameter, offset;
		if (!t.Locate(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, *d3d, parameter, offset))
			return false;

		// Loads from a storage buffer at an address the same for the whole wave can be scalar loads, from a texel
		// buffer every lane loads a word
		const bool ssbo = IsBuffer(d3d->kind) && t.storageBuffers;
		VkDescriptorType type = ssbo ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
			: IsBuffer(d3d->kind) || d3d->kind == DXIL_SPV_RESOURCE_KIND_TYPED_BUFFER ? VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
			: VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;

		*vulkan = {};
		vulkan->buffer_binding.binding = t.Add(type, d3d->range_size, parameter, offset, VK_NULL_HANDLE, ViewType(d3d->kind));
		vulkan->buffer_binding.descriptor_type = ssbo ? DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_SSBO
			: IsBuffer(d3d->kind) ? DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_TEXEL_BUFFER : DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY;
		return true;
	}

	dxil_spv_bool RemapUav(void* userdata, const dxil_spv_uav_d3d_binding* d3d, dxil_spv_uav_vulkan_binding* vulkan)
	{
		auto& t = *static_cast<Translation*>(userdata);
		uint32_t parameter, offset;
		if (!t.Locate(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, d3d->d3d_binding, parameter, offset))
			return false;

		if (d3d->has_counter)
		{
			Log::Error("D3D12OnVk: UAV counters aren't supported");
			return false;
		}

		auto kind = d3d->d3d_binding.kind;
		VkDescriptorType type = IsBuffer(kind) || kind == DXIL_SPV_RESOURCE_KIND_TYPED_BUFFER
			? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;

		*vulkan = {};
		vulkan->buffer_binding.binding = t.Add(type, d3d->d3d_binding.range_size, parameter, offset, VK_NULL_HANDLE,
			ViewType(kind), true);
		vulkan->buffer_binding.descriptor_type = IsBuffer(kind) ? DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_TEXEL_BUFFER
			: DXIL_SPV_VULKAN_DESCRIPTOR_TYPE_IDENTITY;
		return true;
	}

	dxil_spv_bool RemapCbv(void* userdata, const dxil_spv_d3d_binding* d3d, dxil_spv_cbv_vulkan_binding* vulkan)
	{
		auto& t = *static_cast<Translation*>(userdata);
		*vulkan = {};

		// Root constants become push constants
		for (auto& parameter : t.rootSignature->parameters)
		{
			if (parameter.type == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS && parameter.space == d3d->register_space &&
				parameter.reg == d3d->register_index)
			{
				vulkan->push_constant = true;
				vulkan->vulkan.push_constant.offset_in_words = parameter.wordOffset;
				return true;
			}
		}

		uint32_t parameter, offset;
		if (!t.Locate(D3D12_DESCRIPTOR_RANGE_TYPE_CBV, *d3d, parameter, offset))
			return false;

		vulkan->vulkan.uniform_binding.binding = t.Add(VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, d3d->range_size, parameter, offset);
		return true;
	}

	dxil_spv_bool RemapSampler(void* userdata, const dxil_spv_d3d_binding* d3d, dxil_spv_vulkan_binding* vulkan)
	{
		auto& t = *static_cast<Translation*>(userdata);
		*vulkan = {};

		for (auto& sampler : t.rootSignature->samplers)
		{
			if (sampler.space == d3d->register_space && sampler.reg == d3d->register_index)
			{
				vulkan->binding = t.Add(VK_DESCRIPTOR_TYPE_SAMPLER, 1, 0, 0, sampler.sampler);
				return true;
			}
		}

		Log::Error("D3D12OnVk: only static samplers are supported, s{} of space {} isn't one", d3d->register_index,
			d3d->register_space);
		return false;
	}

	void DxilSpirvLog(void*, dxil_spv_log_level level, const char* message)
	{
		if (level >= DXIL_SPV_LOG_LEVEL_WARN)
			Log::Warn("dxil-spirv: {}", message);
	}

	// dxil-spirv turns dot4add_i8packed into OpSDot and an OpIAdd of the accumulator, since D3D12's doesn't saturate.
	// AMD's compiler then reassociates the long chains of adds in XeFG's int8 convolutions, keeping every dot product
	// live until a final sum: twice the registers of D3D12, spills. Each such pair becomes OpSDotAccSat, which it keeps
	// as one accumulating v_dot4 per step. The results only differ where accumulator + dot product leaves the 32-bit
	// range: saturated instead of wrapped, which a network's sums of 8-bit products don't come near. AMD only: other
	// GPUs may have no saturating dot product instruction, and weren't measured
	void FuseDotAccumulate(std::vector<uint32_t>& spirv)
	{
		constexpr uint32_t OpName = 5, OpMemberName = 6, OpTypeInt = 21, OpDecorate = 71, OpMemberDecorate = 72,
			OpIAdd = 128, OpSDot = 4450, OpUDot = 4451, OpSDotAccSat = 4453, OpUDotAccSat = 4454;
		constexpr size_t Header = 5;

		// Uses of every id, counted conservatively: any word after an instruction's opcode that equals it. And the
		// integer type of every id that has one: its instruction's first operand is an integer type
		const uint32_t bound = spirv.size() > Header ? spirv[3] : 0;
		std::vector<uint32_t> uses(bound), types(bound);
		std::vector<bool> intTypes(bound);
		std::vector<size_t> dots(bound, 0); // where each OpSDot/OpUDot result is defined
		for (size_t i = Header; i < spirv.size() && spirv[i] >> 16; i += spirv[i] >> 16)
		{
			const uint32_t op = spirv[i] & 0xFFFF, words = spirv[i] >> 16;
			if (i + words > spirv.size())
				return;

			for (uint32_t w = 1; w < words; w++)
			{
				if (spirv[i + w] < bound)
					uses[spirv[i + w]]++;
			}

			if (op == OpTypeInt && spirv[i + 1] < bound)
				intTypes[spirv[i + 1]] = true;
			else if (words >= 3 && spirv[i + 1] < bound && intTypes[spirv[i + 1]] && spirv[i + 2] < bound &&
				op != OpName && op != OpMemberName && op != OpDecorate && op != OpMemberDecorate)
				types[spirv[i + 2]] = spirv[i + 1];

			// result type, result, vector 1, vector 2, packed vector format
			if ((op == OpSDot || op == OpUDot) && words == 6 && spirv[i + 2] < bound)
			{
				dots[spirv[i + 2]] = i;
				uses[spirv[i + 2]]--;
			}
		}

		// An add of a dot product that only it uses, all of one type, becomes an accumulating dot product
		std::vector<std::pair<size_t, uint32_t>> fusion(spirv.size()); // per add: the dot's index and the accumulator
		std::vector<bool> fused(spirv.size());
		for (size_t i = Header; i < spirv.size() && spirv[i] >> 16; i += spirv[i] >> 16)
		{
			// result type, result, operand 1, operand 2
			if (spirv[i] != (5u << 16 | OpIAdd))
				continue;

			for (int k = 0; k < 2; k++)
			{
				const uint32_t dot = spirv[i + 3 + k], acc = spirv[i + 4 - k];
				const size_t d = dot < bound ? dots[dot] : 0;
				if (d && uses[dot] == 1 && spirv[d + 1] == spirv[i + 1] && acc < bound && types[acc] == spirv[i + 1])
				{
					fusion[i] = { d, acc };
					fused[d] = true;
					break;
				}
			}
		}

		std::vector<uint32_t> out(spirv.begin(), spirv.begin() + std::min(Header, spirv.size()));
		out.reserve(spirv.size());
		for (size_t i = Header; i < spirv.size(); i += std::max(spirv[i] >> 16, 1u))
		{
			if (fused[i])
				continue;

			if (auto [d, acc] = fusion[i]; d)
			{
				const uint32_t accSat = (spirv[d] & 0xFFFF) == OpSDot ? OpSDotAccSat : OpUDotAccSat;
				out.insert(out.end(), { 7u << 16 | accSat, spirv[i + 1], spirv[i + 2], spirv[d + 3], spirv[d + 4], acc,
					spirv[d + 5] });
				continue;
			}

			out.insert(out.end(), spirv.begin() + i, spirv.begin() + std::min(spirv.size(), i + std::max(spirv[i] >> 16, 1u)));
		}

		spirv = std::move(out);
	}

	// The signedness the shader declared for each integer sampled image binding, from its OpTypeImage
	void FindSampledImageSigns(std::span<const uint32_t> spirv, std::vector<Binding>& bindings)
	{
		constexpr uint32_t OpTypeInt = 21, OpTypeImage = 25, OpTypeArray = 28, OpTypeRuntimeArray = 29,
			OpTypePointer = 32, OpVariable = 59, OpDecorate = 71, DecorationBinding = 33;

		std::map<uint32_t, uint32_t> bindingOf, types; // variable to binding; pointer, array or image type to inner type
		std::map<uint32_t, IntegerSign> ints;
		std::vector<std::pair<uint32_t, uint32_t>> variables; // id, pointer type
		for (size_t i = 5; i < spirv.size() && spirv[i] >> 16 && i + (spirv[i] >> 16) <= spirv.size(); i += spirv[i] >> 16)
		{
			const uint32_t op = spirv[i] & 0xFFFF, words = spirv[i] >> 16;
			if (op == OpDecorate && words == 4 && spirv[i + 2] == DecorationBinding)
				bindingOf[spirv[i + 1]] = spirv[i + 3];
			else if (op == OpTypeInt && words == 4)
				ints[spirv[i + 1]] = spirv[i + 3] ? IntegerSign::Signed : IntegerSign::Unsigned;
			else if ((op == OpTypeImage || op == OpTypeArray || op == OpTypeRuntimeArray) && words >= 3)
				types[spirv[i + 1]] = spirv[i + 2];
			else if (op == OpTypePointer && words == 4)
				types[spirv[i + 1]] = spirv[i + 3];
			else if (op == OpVariable && words >= 4)
				variables.push_back({ spirv[i + 2], spirv[i + 1] });
		}

		for (auto [variable, type] : variables)
		{
			auto binding = bindingOf.find(variable);
			if (binding == bindingOf.end() || binding->second >= bindings.size() ||
				bindings[binding->second].type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE)
				continue;

			// Pointer, arrays, image, component type
			for (int depth = 0; depth < 4 && !ints.contains(type) && types.contains(type); depth++)
				type = types[type];

			if (auto sign = ints.find(type); sign != ints.end())
				bindings[binding->second].sign = sign->second;
		}
	}

	// Whether SPIR-V uses Device scope in a barrier or an atomic
	bool UsesDeviceScope(std::span<const uint32_t> spirv)
	{
		constexpr uint32_t OpConstant = 43, OpAtomicStore = 228, OpControlBarrier = 224, OpMemoryBarrier = 225,
			OpAtomicFirst = 227, OpAtomicLast = 242, OpAtomicFlagClear = 319, ScopeDevice = 1;

		std::vector<uint32_t> deviceScope; // constants equal to ScopeDevice
		for (size_t i = 5; i < spirv.size() && spirv[i] >> 16 && i + (spirv[i] >> 16) <= spirv.size(); i += spirv[i] >> 16)
		{
			const uint32_t op = spirv[i] & 0xFFFF, words = spirv[i] >> 16;
			auto device = [&](size_t word)
				{ return word < words && std::ranges::find(deviceScope, spirv[i + word]) != deviceScope.end(); };
			if (op == OpConstant && words == 4 && spirv[i + 3] == ScopeDevice)
				deviceScope.push_back(spirv[i + 2]);
			else if ((op == OpControlBarrier && (device(1) || device(2))) || (op == OpMemoryBarrier && device(1)) ||
				((op == OpAtomicStore || op == OpAtomicFlagClear) && device(2)) ||
				(op >= OpAtomicFirst && op <= OpAtomicLast && op != OpAtomicStore && device(4)))
				return true;
		}

		return false;
	}

	bool Translate(Device* device, const D3D12_SHADER_BYTECODE& bytecode, Translation& translation,
		std::vector<uint32_t>& spirv)
	{
		dxil_spv_set_thread_log_callback(DxilSpirvLog, nullptr);

		dxil_spv_parsed_blob blob = nullptr;
		if (dxil_spv_parse_dxil_blob(bytecode.pShaderBytecode, bytecode.BytecodeLength, &blob) != DXIL_SPV_SUCCESS)
		{
			Log::Error("D3D12OnVk: dxil-spirv can't parse a {} byte shader", bytecode.BytecodeLength);
			return false;
		}

		// OptiScaler enables the Vulkan memory model without its device scope unless the game asked for it, and Device
		// scope is then invalid. A shader using it is translated again to the memory model, which uses QueueFamily
		// scope instead, valid either way. The others stay out of it, translated as before
		bool ok = false;
		for (bool memoryModel : { false, true })
		{
			if (memoryModel && !(ok && device->vulkanMemoryModel && UsesDeviceScope(spirv)))
				break;

			translation.bindings.clear();
			dxil_spv_converter converter = nullptr;
			dxil_spv_create_converter(blob, &converter);
			dxil_spv_converter_set_srv_remapper(converter, RemapSrv, &translation);
			dxil_spv_converter_set_uav_remapper(converter, RemapUav, &translation);
			dxil_spv_converter_set_cbv_remapper(converter, RemapCbv, &translation);
			dxil_spv_converter_set_sampler_remapper(converter, RemapSampler, &translation);
			dxil_spv_converter_set_root_constant_word_count(converter, translation.rootSignature->rootWords);

			// Without it dot4add is emulated with plain integer math
			dxil_spv_option_shader_i8_dot i8Dot{ { DXIL_SPV_OPTION_SHADER_I8_DOT }, device->integerDotProduct };
			dxil_spv_converter_add_option(converter, &i8Dot.base);

			// Storage buffers bind at their first element, any multiple of 4 bytes
			dxil_spv_option_ssbo_alignment ssboAlignment{ { DXIL_SPV_OPTION_SSBO_ALIGNMENT },
				std::max<unsigned>((unsigned)device->properties.limits.minStorageBufferOffsetAlignment, 1) };
			dxil_spv_converter_add_option(converter, &ssboAlignment.base);

			dxil_spv_option_vulkan_memory_model vulkanMemoryModel{ { DXIL_SPV_OPTION_VULKAN_MEMORY_MODEL }, memoryModel };
			dxil_spv_converter_add_option(converter, &vulkanMemoryModel.base);

			ok = dxil_spv_converter_run(converter) == DXIL_SPV_SUCCESS;
			if (ok)
			{
				dxil_spv_compiled_spirv compiled{};
				dxil_spv_converter_get_compiled_spirv(converter, &compiled);

				spirv.assign(static_cast<const uint32_t*>(compiled.data),
					static_cast<const uint32_t*>(compiled.data) + compiled.size / 4);
			}
			else
			{
				Log::Error("D3D12OnVk: dxil-spirv can't translate a {} byte shader", bytecode.BytecodeLength);
			}

			dxil_spv_converter_free(converter);
		}

		if (ok)
		{
			if (device->fuseDots)
				FuseDotAccumulate(spirv);
			FindSampledImageSigns(spirv, translation.bindings);
		}

		dxil_spv_parsed_blob_free(blob);
		return ok;
	}

	// Fences. Nothing is ever submitted, so every signaled value is complete right away
	struct Fence : Object
	{
		static inline const IID Iids[] = { __uuidof(IUnknown), __uuidof(ID3D12Object), __uuidof(ID3D12DeviceChild),
			__uuidof(ID3D12Pageable), __uuidof(ID3D12Fence) };
		static void** VTable();

		std::atomic_uint64_t completed = 0;

		static UINT64 STDMETHODCALLTYPE GetCompletedValue(Fence* self) { return self->completed; }

		static HRESULT STDMETHODCALLTYPE SetEventOnCompletion(Fence*, UINT64, HANDLE event)
		{
			if (event)
				SetEvent(event);

			return S_OK;
		}

		static HRESULT STDMETHODCALLTYPE Signal(Fence* self, UINT64 value)
		{
			self->completed = value;
			return S_OK;
		}
	};

	void** Fence::VTable()
	{
		static void** vtable = BuildVTable("ID3D12Fence", D3D12Vtables::FenceMethods, CommonMethods,
			{ METHOD(Fence, GetCompletedValue), METHOD(Fence, SetEventOnCompletion), METHOD(Fence, Signal) });
		return vtable;
	}

	// Timestamp query heaps
	struct QueryHeap : Object
	{
		static inline const IID Iids[] = { __uuidof(IUnknown), __uuidof(ID3D12Object), __uuidof(ID3D12DeviceChild),
			__uuidof(ID3D12Pageable), __uuidof(ID3D12QueryHeap) };
		static void** VTable();

		VkQueryPool pool = VK_NULL_HANDLE;

		~QueryHeap() { device->vk.vkDestroyQueryPool(device->handle, pool, nullptr); }
	};

	void** QueryHeap::VTable()
	{
		static void** vtable = BuildVTable("ID3D12QueryHeap", D3D12Vtables::QueryHeapMethods, CommonMethods, {});
		return vtable;
	}

	// Command allocators and lists. XeFG's own lists record into the game's command buffer, allocators hold nothing
	struct CommandAllocator : Object
	{
		static inline const IID Iids[] = { __uuidof(IUnknown), __uuidof(ID3D12Object), __uuidof(ID3D12DeviceChild),
			__uuidof(ID3D12Pageable), __uuidof(ID3D12CommandAllocator) };
		static void** VTable();

		static HRESULT STDMETHODCALLTYPE Reset(CommandAllocator*) { return S_OK; }
	};

	void** CommandAllocator::VTable()
	{
		static void** vtable = BuildVTable("ID3D12CommandAllocator", D3D12Vtables::CommandAllocatorMethods, CommonMethods,
			{ METHOD(CommandAllocator, Reset) });
		return vtable;
	}

	// Against everything before and after it, the game's work included
	void FullBarrier(Device* device, VkCommandBuffer cmd, std::span<const VkImageMemoryBarrier> images = {})
	{
		VkMemoryBarrier barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_MEMORY_WRITE_BIT,
			VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT };
		device->vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
			1, &barrier, 0, nullptr, (uint32_t)images.size(), images.data());
		device->unflushed = 0;
		device->waits.Recorded();
	}

	// Between the layer's own commands, all compute dispatches and transfers after a FullBarrier: makes what was written
	// since the last barrier available, and visible to all of them. Writing nothing in between, the order is all it
	// needs. A FullBarrier every time flushes the color and depth caches too, which RADV waits for with an end of pipe
	// event (on GFX10.3 the command processor stalls on its write), where vkd3d-proton's barriers for the same D3D12
	// calls only wait for the shaders. indirect: also for the groups of an indirect dispatch
	void Barrier(Device* device, VkCommandBuffer cmd, std::span<VkImageMemoryBarrier> images = {}, bool indirect = false)
	{
		constexpr VkPipelineStageFlags Stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
		constexpr VkAccessFlags Accesses = VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_READ_BIT |
			VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
		const VkAccessFlags written = device->unflushed.exchange(0);
		device->launched = VK_NULL_HANDLE;

		for (auto& image : images)
		{
			image.srcAccessMask = written;
			image.dstAccessMask = Accesses;
		}

		VkMemoryBarrier barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, written, written ? Accesses : 0 };
		if (indirect && written)
			barrier.dstAccessMask |= VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
		device->vk.vkCmdPipelineBarrier(cmd, Stages, indirect ? Stages | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT : Stages, 0, 1, &barrier, 0,
			nullptr, (uint32_t)images.size(), images.data());
		device->waits.Recorded();
	}

	// Nothing says which pipeline stage a launch is or what its accesses are called: DXVK takes all commands and memory
	// reads and writes for a launch's resources, and so must the barriers on both sides of it, FullBarrier's
	void Launch(Device* device, VkCommandBuffer cmd, const CudaKernel& kernel, uint32_t gridX, uint32_t gridY,
		std::span<const uint64_t> arguments)
	{
		// NVAPI's packed arguments the way vkd3d-proton hands them on: no parameters, and one "extra", a list of keys and
		// values with the buffer under 1 and under 2 its size, which the driver reads as a size_t (DXVK's note; vkd3d-proton
		// gives it 32 bits)
		const size_t size = arguments.size_bytes();
		const void* const extras[] = { reinterpret_cast<const void*>(uintptr_t(1)), arguments.data(),
			reinterpret_cast<const void*>(uintptr_t(2)), &size, nullptr };

		VkCuLaunchInfoNVX info{ VK_STRUCTURE_TYPE_CU_LAUNCH_INFO_NVX };
		info.function = kernel.function;
		info.gridDimX = gridX;
		info.gridDimY = gridY;
		info.gridDimZ = 1;
		info.blockDimX = kernel.threads;
		info.blockDimY = 1;
		info.blockDimZ = 1;
		info.extraCount = 1;
		info.pExtras = extras;
		device->vk.vkCmdCuLaunchKernelNVX(cmd, &info);
	}

	// The barrier that was asked for and left for later (TunedWaits.h), if any
	void Settle(Device* device, VkCommandBuffer cmd)
	{
		if (device->waits.pending)
			Barrier(device, cmd);
	}

	// What a pass uses of a resource, for TunedWaits. The memory of the game's own images isn't known: false if it writes one
	bool Uses(const Resource* r, bool write, std::vector<TunedWaits::Memory>& used)
	{
		if (!r || (r->external && write))
			return false;
		used.push_back({ r->image ? (uint64_t)r->image : (uint64_t)r->buffer, r->heap, r->heapOffset, r->heapSize, write });
		return true;
	}

	VkImageMemoryBarrier ImageBarrier(VkImage image, VkImageAspectFlags aspect, VkImageLayout from, VkImageLayout to)
	{
		VkImageMemoryBarrier barrier{ VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER };
		barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
		barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
		barrier.oldLayout = from;
		barrier.newLayout = to;
		barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
		barrier.image = image;
		barrier.subresourceRange = { aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS };
		return barrier;
	}

	// The layout a wrapped image is in, in a D3D12 state. Matches the states OptiScaler gives DLSSG's Vulkan resources
	VkImageLayout StateLayout(D3D12_RESOURCE_STATES state, VkFormat format)
	{
		if (state == D3D12_RESOURCE_STATE_COPY_DEST)
			return VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;

		if (state == D3D12_RESOURCE_STATE_COPY_SOURCE)
			return VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;

		if (state == D3D12_RESOURCE_STATE_RENDER_TARGET)
			return VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;

		if (state == D3D12_RESOURCE_STATE_DEPTH_WRITE)
			return VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;

		if (state && !(state & ~(D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_DEPTH_READ)))
			return IsDepth(format) ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

		return VK_IMAGE_LAYOUT_GENERAL;
	}

	VkImageLayout Layout(const Resource* resource) { return resource->external ? resource->layout : VK_IMAGE_LAYOUT_GENERAL; }

	struct CommandList : Object
	{
		static inline const IID Iids[] = { __uuidof(IUnknown), __uuidof(ID3D12Object), __uuidof(ID3D12DeviceChild),
			__uuidof(ID3D12CommandList), __uuidof(ID3D12GraphicsCommandList), __uuidof(ID3D12GraphicsCommandList1),
			__uuidof(ID3D12GraphicsCommandList2) }; // 2 for WriteBufferImmediate, of 1 there's nothing
		static void** VTable();

		VkCommandBuffer cmd = VK_NULL_HANDLE;
		CommandAllocator* allocator = nullptr; // null for wrapped command buffers
		bool started = false;

		PipelineState* pipeline = nullptr;
		RootSignature* rootSignature = nullptr;
		std::vector<UINT64> tables;
		std::vector<uint32_t> rootWords;

		using Step = Recorded;
		struct OpticalInputs
		{
			uint32_t width = 0, height = 0; // the output's
			bool packed = false, full = false; // PipelineState's, of the warp
			DispatchInfo warp{}; // that stores no warp by optical flow
			float jitter[2]{}; // with motion vectors of the output's size, which the warp doesn't use
			// flow, previous color, current color; with the motion map, motion vectors and thresholds; for Sharper motion the
			// projected motion vectors
			Resource* sources[6]{};
			Resource* warps[4]{};
			Resource* tensor = nullptr;
			VkDescriptorImageInfo colors[2]{}, sampler{};
			VkDescriptorBufferInfo flow{}, splat{}; // splat: null without Sharper motion
			bool sharp = false; // the composition coming is the sharper one
			bool unet = false;
			bool fast = false; // the warp is the rewritten one
			// The motion map's dispatches, null set without it (TunedWarp.inl)
			VkPipeline motionMap = VK_NULL_HANDLE, mapWarp = VK_NULL_HANDLE;
			VkPipelineLayout mapLayout = VK_NULL_HANDLE;
			VkDescriptorSet mapSet = VK_NULL_HANDLE;
			UINT mapX = 0, mapY = 0;
			bool columns = false; // the splat it reads is by columns (TunedSplat.inl)
			VkDescriptorImageInfo maps[2]{}, motion{}, noise{};
		} optical;
		std::vector<Step> steps;
		// used: the memory of a pass that TunedWaits knows, null for the others
		void Emit(const DispatchInfo& info, const uint32_t* words, uint32_t count,
			const std::vector<TunedWaits::Memory>* used = nullptr);
		// Cleaner UI's dispatches (OpticalDispatch), with the composition's constants, each after the ones before it and next to one that
		// XeFG needs: the motion map's, the warp's and the network's. Without a set where there's nothing to do
		struct HudPasses
		{
			DispatchInfo mask, raw[2], grow, trials, layer, made[2], found, tiles; // raw: next to the mask's
			DispatchInfo bare; // next to the motion map's too: in place of all of those but the last, or only to look at the game's image
			DispatchInfo drawn, coarse, fine, spread; // after it, in the first case
			VkBuffer lists;    // written by trials and tiles: the tiles of layer and made, and of the compositions
			VkBuffer watched, counts; // where bare counts, and where that goes from there, for the CPU
			VkBufferCopy counted;
			uint32_t words[48], bareWords[48]; // MapWords. bare's own
		};
		// Its images' views: 0, this pair's and 1, the one's before. The tiles with interface
		struct HudImages
		{
			VkDescriptorImageInfo masks[2]{}, tiles{}, wides[2]{}, layers[2]{}, ways[2]{}, scenes{};
			VkDescriptorBufferInfo lists{}, bareLists{};
			// The real frames without interface (0, the older one), and the tiles where they differ from the shown ones: the game's, in place of all
			// of those with byBare or only to be looked at, and the ones made here. written: these as whole numbers
			struct Frames { VkDescriptorImageInfo bare[2]{}, tiles[2]{}, smalls[2]{}; } game, made;
			VkDescriptorImageInfo written[2]{};
			bool byBare = false;
			VkDescriptorImageInfo sways[2]{}; // how far each tile's went, and what for
			VkBuffer counts = VK_NULL_HANDLE; // HudPasses'
			VkBufferCopy counted{};
		};
		void FlushOptical(bool useOptical = false, bool map = false, const HudPasses* hud = nullptr);
		bool PrepareMap(std::span<const VkWriteDescriptorSet> writes);
		DispatchInfo OwnWarp(VkPipeline kernel, const DispatchInfo& info, std::span<const VkWriteDescriptorSet> writes);
		std::vector<VkWriteDescriptorSet> OwnWarpWrites(VkDescriptorSet set, std::span<const VkWriteDescriptorSet> writes, bool stored,
			VkDescriptorBufferInfo (&buffers)[2]);
		bool PrepareHud(HudImages& images);
		bool ColumnSplat(const DispatchInfo& info, std::span<const VkWriteDescriptorSet> writes, const std::vector<TunedWaits::Memory>* used);
		void UndoColumns();
		bool OpticalDispatch(const DispatchInfo& info, std::span<const VkWriteDescriptorSet> writes, bool redirected);
		bool OpticalLaunch(const CudaKernel& kernel, uint32_t gridX, uint32_t gridY, std::span<const uint64_t> arguments);

		// Only this evaluation's wrapped list can use its own destination. The XeFG resource,
		// descriptor heap and ppOutputs array never change. A fresh Vulkan set captures the view.
		struct OutputRoute
		{
			Resource* slot = nullptr;
			Resource* target = nullptr;
			bool written = false;
		} route;

		bool FullComposition(UINT x, UINT y, UINT z) const
		{
			if (!route.slot || !pipeline->finalComposition || rootWords.size() < 14)
				return false;
			// 6108B writes C8,C9 + pixel inside C12,C13. Never lose letterboxing or stale borders.
			const auto& desc = route.slot->desc;
			return !rootWords[8] && !rootWords[9] && rootWords[12] == desc.Width && rootWords[13] == desc.Height &&
				x == (desc.Width + 7) / 8 && y == (desc.Height + 7) / 8 && z == 1;
		}

		// If the composition wasn't the last use after all, materialize the private image before
		// the next consumer. Both images are in GENERAL and vkd3d's output supports D3D12 copies.
		// Revert to the normal final copy for this call. No readback and no extra work on the fast path.
		void RestoreOutput()
		{
			if (!route.written)
				return;
			Barrier(device, cmd);
			VkImageCopy region{};
			region.srcSubresource = region.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
			region.extent = { uint32_t(route.slot->desc.Width), route.slot->desc.Height, 1 };
			device->vk.vkCmdCopyImage(cmd, route.target->image, VK_IMAGE_LAYOUT_GENERAL, route.slot->image,
				VK_IMAGE_LAYOUT_GENERAL, 1, &region);
			device->unflushed |= VK_ACCESS_TRANSFER_WRITE_BIT;
			Barrier(device, cmd);
			route = {};
		}

		~CommandList()
		{
			FlushOptical();
			if (allocator)
				Object::Release(allocator);
			else if (device->current == cmd)
				device->current = VK_NULL_HANDLE;
		}

		// XeFG's own lists only record while an evaluation is in progress, during its Init
		void Begin()
		{
			cmd = device->current;
			if (!cmd)
				Log::Error("D3D12OnVk: a command list began outside an evaluation");

			started = false;
			pipeline = nullptr;
			rootSignature = nullptr;
		}

		// Keeps object alive until the GPU is done with this evaluation's work: for XeFG's own lists, and wrapped
		// images a dispatch reads, whose views the descriptor set holds past the evaluation that wrapped them
		void Hold(void* object, bool wrapped = false)
		{
			if (!allocator && !wrapped)
				return;

			auto o = reinterpret_cast<Object*>(object);
			Object::AddRef(o);
			std::scoped_lock lock(device->mutex);
			device->held[device->poolSlot].push_back(o);
		}

		// Before a copy from or to the splat's buffer: what XeFG's own splat leaves there
		void KeepSplat(const Resource* used)
		{
			if (!used || used != device->columns.splatted)
				return;
			FlushOptical();
			UndoColumns();
		}

		// Every recording method starts here. The first command waits for everything submitted before it and new
		// images leave VK_IMAGE_LAYOUT_UNDEFINED. listed: the caller sees to TunedWaits, the others' work isn't known to it
		VkCommandBuffer Record(bool batchable = false, bool listed = false)
		{
			if (auto* owner = device->opticalOwner; owner && (owner != this || !batchable))
				owner->FlushOptical();
			device->launched = VK_NULL_HANDLE;
			std::vector<VkImageMemoryBarrier> barriers;
			bool filled = false;
			{
				std::scoped_lock lock(device->mutex);
				if (!steps.empty() && (!device->uninitialized.empty() || !device->unfilled.empty()))
					FlushOptical();
				if (!listed || !device->unfilled.empty())
					Settle(device, cmd);
				for (auto& [image, aspect] : device->uninitialized)
					barriers.push_back(ImageBarrier(image, aspect, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL));

				for (Resource* buffer : device->unfilled)
					device->vk.vkCmdFillBuffer(cmd, buffer->buffer, 0, VK_WHOLE_SIZE, 0);

				filled = !device->unfilled.empty();
				device->uninitialized.clear();
				device->unfilled.clear();
			}

			if (!started || !barriers.empty() || filled)
				FullBarrier(device, cmd, barriers);
			if (!listed)
				device->waits.Unknown();

			started = true;
			return cmd;
		}

		// The game's command buffer can be a compute queue's, which makes no difference here
		static D3D12_COMMAND_LIST_TYPE STDMETHODCALLTYPE GetType(CommandList*) { return D3D12_COMMAND_LIST_TYPE_DIRECT; }

		static HRESULT STDMETHODCALLTYPE Close(CommandList* self) { return self->allocator ? S_OK : E_FAIL; }

		static HRESULT STDMETHODCALLTYPE Reset(CommandList* self, ID3D12CommandAllocator* allocator, ID3D12PipelineState* state)
		{
			if (!self->allocator)
				return E_FAIL;

			Object::AddRef(As<CommandAllocator>(allocator));
			Object::Release(self->allocator);
			self->allocator = As<CommandAllocator>(allocator);

			self->Begin();
			self->pipeline = As<PipelineState>(state);
			return S_OK;
		}

		static void STDMETHODCALLTYPE SetPipelineState(CommandList* self, ID3D12PipelineState* state)
		{
			self->pipeline = As<PipelineState>(state);
		}

		static void STDMETHODCALLTYPE SetDescriptorHeaps(CommandList*, UINT, ID3D12DescriptorHeap* const*) {}

		static void STDMETHODCALLTYPE SetComputeRootSignature(CommandList* self, ID3D12RootSignature* rootSignature)
		{
			self->rootSignature = As<RootSignature>(rootSignature);
			self->tables.assign(self->rootSignature->parameters.size(), 0);
			self->rootWords.assign(self->rootSignature->rootWords, 0);
		}

		static void STDMETHODCALLTYPE SetComputeRootDescriptorTable(CommandList* self, UINT index,
			D3D12_GPU_DESCRIPTOR_HANDLE base)
		{
			self->tables[index] = base.ptr;
		}

		static void STDMETHODCALLTYPE SetComputeRoot32BitConstant(CommandList* self, UINT index, UINT value, UINT offset)
		{
			self->rootWords[self->rootSignature->parameters[index].wordOffset + offset] = value;
		}

		static void STDMETHODCALLTYPE SetComputeRoot32BitConstants(CommandList* self, UINT index, UINT count,
			const void* data, UINT offset)
		{
			memcpy(self->rootWords.data() + self->rootSignature->parameters[index].wordOffset + offset, data, count * 4);
		}

		// Root descriptors: the buffer's GPU address takes the table's place
		static void STDMETHODCALLTYPE SetComputeRootConstantBufferView(CommandList* self, UINT index,
			D3D12_GPU_VIRTUAL_ADDRESS address)
		{
			self->tables[index] = address;
		}

		static void STDMETHODCALLTYPE SetComputeRootShaderResourceView(CommandList* self, UINT index,
			D3D12_GPU_VIRTUAL_ADDRESS address)
		{
			self->tables[index] = address;
		}

		static void STDMETHODCALLTYPE SetComputeRootUnorderedAccessView(CommandList* self, UINT index,
			D3D12_GPU_VIRTUAL_ADDRESS address)
		{
			self->tables[index] = address;
		}

		static void STDMETHODCALLTYPE Dispatch(CommandList* self, UINT x, UINT y, UINT z);

		static void STDMETHODCALLTYPE ResourceBarrier(CommandList* self, UINT count, const D3D12_RESOURCE_BARRIER* barriers)
		{
			const VkCommandBuffer launched = self->device->launched;
			auto cmd = self->Record(true, true);
			std::vector<VkImageMemoryBarrier> images;

			for (UINT i = 0; i < count; i++)
			{
				if (barriers[i].Type != D3D12_RESOURCE_BARRIER_TYPE_TRANSITION)
					continue;

				auto resource = As<Resource>(barriers[i].Transition.pResource);
				if (!resource->external)
					continue;

				VkImageLayout from = StateLayout(barriers[i].Transition.StateBefore, resource->format->vk);
				VkImageLayout to = StateLayout(barriers[i].Transition.StateAfter, resource->format->vk);
				resource->layout = to;
				resource->state = barriers[i].Transition.StateAfter;

				if (resource->ownerLayout && !std::exchange(resource->borrowed, true))
				{
					from = resource->ownerLayout(barriers[i].Transition.StateBefore);
					Object::AddRef(resource);
					std::scoped_lock lock(self->device->mutex);
					self->device->borrowed.push_back(resource);
				}

				if (from != to)
					images.push_back(ImageBarrier(resource->image, Aspect(resource->format->vk), from, to));
			}

			if (!self->steps.empty())
			{
				// Internal resources stay in GENERAL. FlushOptical puts a memory barrier after
				// each saved dispatch, but the port's own that ask for none. External layout changes must stay in their original order.
				if (images.empty())
				{
					self->steps.back().waited = true;
					return;
				}
				self->FlushOptical();
			}
			// Nothing recorded since the last barrier, which already waits for everything before it: XeFG's UAV barriers
			// after the dispatches the network port leaves out or replaces come one after another
			if (images.empty() && !self->device->unflushed)
			{
				self->device->launched = launched;
				return;
			}
			if (images.empty() && self->device->waits.Defer())
				return;

			Barrier(self->device, cmd, images);
		}

		static void STDMETHODCALLTYPE CopyBufferRegion(CommandList* self, ID3D12Resource* destination, UINT64 destinationOffset,
			ID3D12Resource* source, UINT64 sourceOffset, UINT64 bytes)
		{
			self->Hold(destination);
			self->Hold(source);
			VkBufferCopy region{ sourceOffset, destinationOffset, bytes };
			auto cmd = self->Record();
			self->KeepSplat(As<Resource>(destination));
			self->KeepSplat(As<Resource>(source));
			self->device->vk.vkCmdCopyBuffer(cmd, As<Resource>(source)->buffer, As<Resource>(destination)->buffer,
				1, &region);
			self->device->unflushed |= VK_ACCESS_TRANSFER_WRITE_BIT;
		}

		static void STDMETHODCALLTYPE CopyTextureRegion(CommandList* self, const D3D12_TEXTURE_COPY_LOCATION* destination,
			UINT x, UINT y, UINT z, const D3D12_TEXTURE_COPY_LOCATION* source, const D3D12_BOX* box);

		static void STDMETHODCALLTYPE CopyResource(CommandList* self, ID3D12Resource* destination, ID3D12Resource* source);

		static void STDMETHODCALLTYPE ClearUnorderedAccessViewUint(CommandList* self, D3D12_GPU_DESCRIPTOR_HANDLE,
			D3D12_CPU_DESCRIPTOR_HANDLE cpuHandle, ID3D12Resource* resource, const UINT values[4], UINT rectCount,
			const D3D12_RECT*)
		{
			auto cmd = self->Record(false, true);
			auto r = As<Resource>(resource);
			if (self->route.slot == r)
				self->RestoreOutput();

			// The view's range, typed views have it too
			const Descriptor& descriptor = DescriptorAt(cpuHandle.ptr);
			const bool view = !r->image && (descriptor.kind == Descriptor::Buffer || descriptor.kind == Descriptor::TexelBuffer);
			const VkDeviceSize offset = view ? descriptor.buffer.offset : 0;
			VkDeviceSize size = view ? descriptor.buffer.range & ~3ull : VK_WHOLE_SIZE;

			// A splat by columns takes one more than the grid (two words per cell), which can be past XeFG's view but not past what
			// the warp has of the buffer
			auto& columns = self->device->columns;
			const auto [width, height] = self->device->grid;
			const VkDeviceSize grid = VkDeviceSize(width) * height * 8, wide = columns.Bytes(width, height);
			const bool ready = columns.on && grid && view && r == columns.buffer && offset == columns.offset && wide <= columns.range &&
				size >= grid && !values[0];
			if (view && r == columns.buffer)
				columns.clear = ready;
			if (r == columns.splatted && view && offset == columns.offset && size >= VkDeviceSize(columns.width) * columns.height * 8)
				columns.splatted = nullptr; // gone, whichever splat it was
			else if (r == columns.splatted)
				self->UndoColumns(); // not seen from XeFG
			if (ready)
				size = std::max(size, wide);

			// XeFG clears the splat's target between two passes that have nothing to do with it
			auto& waits = self->device->waits;
			std::vector<TunedWaits::Memory> used;
			if (const bool known = Uses(r, true, used); !known || waits.Needed(used))
				Settle(self->device, cmd);
			if (used.empty())
				waits.Unknown();
			else
				waits.Add(used);
			self->device->unflushed |= VK_ACCESS_TRANSFER_WRITE_BIT;

			if (rectCount)
				Log::Warn("D3D12OnVk: ClearUnorderedAccessViewUint rects are ignored");

			if (r->image)
			{
				VkClearColorValue color;
				memcpy(color.uint32, values, sizeof(color.uint32));
				VkImageSubresourceRange range{ VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0,
					VK_REMAINING_ARRAY_LAYERS };
				self->device->vk.vkCmdClearColorImage(cmd, r->image, Layout(r), &color, 1, &range);
				return;
			}

			// ponytail: fills with the first value only, enough for the zero clears seen so far
			self->device->vk.vkCmdFillBuffer(cmd, r->buffer, offset, size, values[0]);
		}

		// Timestamps only, written once all work recorded before them is done
		static void STDMETHODCALLTYPE EndQuery(CommandList* self, ID3D12QueryHeap* heap, D3D12_QUERY_TYPE type, UINT index)
		{
			if (type != D3D12_QUERY_TYPE_TIMESTAMP)
				return;

			auto cmd = self->Record();
			VkQueryPool pool = As<QueryHeap>(heap)->pool;
			self->device->vk.vkCmdResetQueryPool(cmd, pool, index, 1);
			self->device->vk.vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool, index);
		}

		static void STDMETHODCALLTYPE ResolveQueryData(CommandList* self, ID3D12QueryHeap* heap, D3D12_QUERY_TYPE type,
			UINT first, UINT count, ID3D12Resource* destination, UINT64 offset)
		{
			if (type != D3D12_QUERY_TYPE_TIMESTAMP)
				return;

			self->device->vk.vkCmdCopyQueryPoolResults(self->Record(), As<QueryHeap>(heap)->pool, first, count,
				As<Resource>(destination)->buffer, offset, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
			self->device->unflushed |= VK_ACCESS_TRANSFER_WRITE_BIT;
		}

		// Whatever the mode asks for, once all of the layer's work recorded before it is done, and visible to a CPU that
		// has the buffer mapped. For GpuProgress, by which what that work uses is destroyed
		static void STDMETHODCALLTYPE WriteBufferImmediate(CommandList* self, UINT count,
			const D3D12_WRITEBUFFERIMMEDIATE_PARAMETER* parameters, const D3D12_WRITEBUFFERIMMEDIATE_MODE*)
		{
			auto cmd = self->Record();
			auto& vk = self->device->vk;
			Barrier(self->device, cmd);

			for (UINT i = 0; i < count; i++)
			{
				uint64_t offset = 0;
				if (Resource* buffer = self->device->FindAddress(parameters[i].Dest, offset))
					vk.vkCmdFillBuffer(cmd, buffer->buffer, offset, sizeof(uint32_t), parameters[i].Value);
			}

			const VkMemoryBarrier barrier{ VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT,
				VK_ACCESS_HOST_READ_BIT };
			vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &barrier, 0, nullptr, 0,
				nullptr);
			self->device->unflushed |= VK_ACCESS_TRANSFER_WRITE_BIT;
		}
	};

	bool capturing = false; // a shot is being recorded (TunedCapture.inl): the optical path stays off

#include "TunedOptical.inl"
#include "TunedWarp.inl"
#include "TunedSplat.inl"
#include "TunedCapture.inl"

	void CommandList::Dispatch(CommandList* self, UINT x, UINT y, UINT z)
	{
		self->Record(true, true);
		auto& vk = self->device->vk;
		auto pso = self->pipeline;
		// What it uses, for TunedWaits, while all of it is known
		std::vector<TunedWaits::Memory> used;
		bool known = self->device->waits.on;
		const bool full = self->FullComposition(x, y, z);
		bool redirected = false;
		const bool reading = std::exchange(self->device->columns.reading, false);
		bool splatted = false, target = false; // the buffer with a splat by columns is among what it uses, or the one it could go to
		const auto uses = [&](const Resource* r, bool write)
			{
				splatted = splatted || (r && r == self->device->columns.splatted);
				target = target || (r && write && r == self->device->columns.buffer);
			};

		bool fast = pso->fast && Plugin::options.fastWarp;
		DispatchInfo info{ fast ? pso->fast : pso->pipeline, pso->layout, VK_NULL_HANDLE, x, y, z };

		if (!pso->bindings.empty())
		{
			size_t total = 0;
			for (auto& b : pso->bindings)
				total += b.count;

			std::vector<VkWriteDescriptorSet> writes;
			std::vector<VkDescriptorImageInfo> images;
			std::vector<VkDescriptorBufferInfo> buffers;
			std::vector<VkBufferView> views;
			images.reserve(total);
			buffers.reserve(total);
			views.reserve(total);

			// OpticalDispatch gives the last composition a set of its own: this one only if it doesn't take it
			const bool later = pso->finalComposition && !self->steps.empty();
			VkDescriptorSet set = later ? VK_NULL_HANDLE : self->device->AllocateSet(pso->setLayout);
			if (!set && !later)
				return;
			info.set = set;

			for (auto& b : pso->bindings)
			{
				if (b.sampler)
					continue;

				VkWriteDescriptorSet write{ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, b.binding, 0, b.count, b.type };
				write.pImageInfo = images.data() + images.size();
				write.pBufferInfo = buffers.data() + buffers.size();
				write.pTexelBufferView = views.data() + views.size();

				UINT64 table = self->tables[b.parameter];
				if (b.parameter < pso->rootDescriptors.size() && pso->rootDescriptors[b.parameter])
				{
					// The buffer from its address on, as words
					uint64_t offset = 0;
					Resource* r = self->device->FindAddress(table, offset);
					if (!r)
					{
						Log::Error("D3D12OnVk: binding {} of a dispatch has no buffer at its address", b.binding);
						known = false;
						continue;
					}
					known = known && Uses(r, b.write, used);
					uses(r, b.write);

					if (b.type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER || b.type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER)
						views.push_back(r->BufferView(VK_FORMAT_R32_UINT, offset, (r->desc.Width - offset) & ~3ull));
					else
						buffers.push_back({ r->buffer, offset, VK_WHOLE_SIZE });

					writes.push_back(write);
					continue;
				}

				for (uint32_t i = 0; i < b.count; i++)
				{
					static const Descriptor empty;
					const Descriptor& d = table ? DescriptorAt(table + (b.offset + i) * sizeof(Descriptor)) : empty;

					// Never seen from XeFG, null descriptors would need stand-ins
					if (d.kind == Descriptor::Empty)
						Log::Error("D3D12OnVk: binding {} of a dispatch has no descriptor", b.binding);
					known = known && Uses(d.resource, b.write, used);
					uses(d.resource, b.write);

					switch (b.type)
					{
					case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
					case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
					{
						if (self->route.slot && d.resource == self->route.slot)
						{
							self->RestoreOutput();
							Resource* target = self->route.target;
							if (full && target && b.type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE && b.count == 1 &&
								b.viewType == VK_IMAGE_VIEW_TYPE_2D && d.kind == Descriptor::Image &&
								d.key == ViewKey{ VK_IMAGE_VIEW_TYPE_2D, target->format->vk, 0, 1, 0, 1 })
							{
								if (auto output = target->ImageView(d.key))
								{
									self->Hold(target, true);
									images.push_back({ VK_NULL_HANDLE, output, VK_IMAGE_LAYOUT_GENERAL });
									redirected = true;
									break;
								}
							}
						}
						// The view's integer components must have the signedness the shader declared, where D3D12 reads
						// them through the view's. The layer's own images are mutable, external ones keep their view.
						// A signed view read as unsigned is sign-extended on D3D12, zero-extended here: XeFG's one such
						// read masks the extended bits off
						VkImageView view = d.imageView;
						const VkFormat format = d.kind == Descriptor::Image && !d.resource->external
							? WithSign(d.key.format, b.sign) : d.key.format;
						if (d.kind == Descriptor::Image && (d.key.type != b.viewType || format != d.key.format))
						{
							ViewKey key = d.key;
							key.type = b.viewType;
							key.format = format;
							if (key.type == VK_IMAGE_VIEW_TYPE_2D)
								key.layers = 1;

							view = d.resource->ImageView(key);
						}

						// Wrapped images are read in the layout their last barrier put them in
						const bool sampled = b.type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE && d.kind == Descriptor::Image;
						images.push_back({ VK_NULL_HANDLE, view, sampled ? Layout(d.resource) : VK_IMAGE_LAYOUT_GENERAL });
						if (d.kind == Descriptor::Image && d.resource->external)
							self->Hold(d.resource, true);
						break;
					}
					case VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER:
					case VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER:
						views.push_back(d.bufferView);
						break;
					default:
						buffers.push_back(d.buffer);
						break;
					}
				}

				writes.push_back(write);
			}

			if (!later)
				vk.vkUpdateDescriptorSets(self->device->handle, (uint32_t)writes.size(), writes.data(), 0, nullptr);
			if (fast && pso->fastOwn)
			{
				info = self->OwnWarp(pso->fast, info, writes);
				if (!info.set)
					fast = false, info = { pso->pipeline, pso->layout, set, x, y, z };
			}
			if (pso->splat && self->ColumnSplat(info, writes, known ? &used : nullptr))
				return;
			if (pso->splat)
				Plugin::options.columnSplatActive = false;
			if ((!self->steps.empty() || (pso->warp && pso->HasOptical() && Plugin::options.opticalCompose)) &&
				self->OpticalDispatch(info, writes, redirected))
				return;
			if (later)
			{
				info.set = self->device->AllocateSet(pso->setLayout);
				if (!info.set)
					return;
				for (auto& write : writes)
					write.dstSet = info.set;
				vk.vkUpdateDescriptorSets(self->device->handle, (uint32_t)writes.size(), writes.data(), 0, nullptr);
			}
			// Why neither Optical warp nor what goes by it runs, for the log
			static std::atomic_bool otherLogged = false, unusedLogged = false;
			if (pso->otherWarp && self->device->uiPair && !otherLogged.exchange(true))
				Log::Info("Cleaner UI: not with the warp XeFG uses here, which isn't one that this build knows");
			if (pso->warp && pso->HasOptical() && self->steps.empty() && Plugin::options.opticalCompose && !Plugin::options.profile &&
				!capturing && self->rootWords.size() == 51 && !unusedLogged.exchange(true))
				Log::Info("Optical warp: XeFG's own warp in a frame of {}x{}, with a network of {}x{} in {}x{} and a flow of {}x{}", self->rootWords[38],
					self->rootWords[39], self->rootWords[28], self->rootWords[29], self->rootWords[30], self->rootWords[31],
					self->rootWords[36], self->rootWords[37]);
			if (pso->finalComposition && self->optical.sharp)
			{
				self->device->sharpFailed = true;
				Log::Warn("Sharper motion: not in the composition by quads after all, in a pass of its own from now on");
			}
		}

		if (!self->steps.empty())
			self->FlushOptical();
		// Told here and not before trying: the menu is drawn meanwhile, and it would show this for a moment
		if (pso->finalComposition)
			Plugin::options.opticalActive = false, Plugin::CleanUiRuns(0);
		if (pso->finalComposition && !Plugin::options.opticalCompose)
			self->device->withoutOptical = 0;
		// Not while the first kernels are being created
		else if (pso->finalComposition && !Plugin::options.profile && !capturing && ++self->device->withoutOptical == 500)
		{
			const auto word = [&](size_t i) { return i < self->rootWords.size() ? self->rootWords[i] : 0; };
			Log::Info("Optical warp in composition: on, but XeFG's own runs. {}x{} from {} {} in {}, HUD mode {}, debug {}, kernels {}, Sharper motion {}",
				word(12), word(13), word(8), word(9), pso->packed ? "8 bits" : "10 bits", word(14), word(15), pso->optical ? "ready" : "missing",
				Plugin::options.sharpBlend ? "on" : "off");
		}
		if (splatted && !reading)
			self->UndoColumns();
		if (target)
			self->device->columns.clear = false;
		if (pso->warp)
			Plugin::options.fastWarpActive = fast ? 1 : 0;
		known = known && !redirected; // that one writes the game's image
		if (!known || self->device->waits.Needed(used))
			Settle(self->device, self->cmd);
		self->Emit(info, self->rootWords.data(), pso->rootWords, known ? &used : nullptr);
		if (capturing)
			SaveDispatch(*self, redirected ? self->route.target : nullptr, x, y, z);
		if (redirected)
			self->route.written = true;
	}

	void CommandList::CopyTextureRegion(CommandList* self, const D3D12_TEXTURE_COPY_LOCATION* destination, UINT x, UINT y,
		UINT z, const D3D12_TEXTURE_COPY_LOCATION* source, const D3D12_BOX* box)
	{
		auto cmd = self->Record();
		auto& vk = self->device->vk;
		auto dst = As<Resource>(destination->pResource);
		auto src = As<Resource>(source->pResource);
		self->KeepSplat(dst);
		self->KeepSplat(src);
		if (self->route.slot == dst || self->route.slot == src)
			self->RestoreOutput();
		self->Hold(dst);
		self->Hold(src);
		self->device->unflushed |= VK_ACCESS_TRANSFER_WRITE_BIT;

		VkOffset3D srcOffset = box ? VkOffset3D{ (int32_t)box->left, (int32_t)box->top, (int32_t)box->front } : VkOffset3D{};
		VkOffset3D dstOffset{ (int32_t)x, (int32_t)y, (int32_t)z };

		auto extentOf = [box](const Resource* r, uint32_t subresource)
			{
				if (box)
					return VkExtent3D{ box->right - box->left, box->bottom - box->top, box->back - box->front };

				uint32_t mip = subresource % r->mips;
				return VkExtent3D{ std::max(1u, (uint32_t)r->desc.Width >> mip), std::max(1u, r->desc.Height >> mip),
					r->desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? std::max(1u, (uint32_t)r->desc.DepthOrArraySize >> mip) : 1u };
			};

		if (source->Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT)
		{
			auto& footprint = source->PlacedFootprint;
			uint32_t bytes = dst->format->bytes;

			VkBufferImageCopy region{};
			region.bufferOffset = footprint.Offset + srcOffset.z * footprint.Footprint.RowPitch * footprint.Footprint.Height +
				srcOffset.y * footprint.Footprint.RowPitch + srcOffset.x * bytes;
			region.bufferRowLength = footprint.Footprint.RowPitch / bytes;
			region.bufferImageHeight = footprint.Footprint.Height;
			region.imageSubresource = dst->Subresource(destination->SubresourceIndex);
			region.imageOffset = dstOffset;
			region.imageExtent = box ? extentOf(dst, 0)
				: VkExtent3D{ footprint.Footprint.Width, footprint.Footprint.Height, footprint.Footprint.Depth };
			vk.vkCmdCopyBufferToImage(cmd, src->buffer, dst->image, Layout(dst), 1, &region);
		}
		else if (destination->Type == D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT)
		{
			auto& footprint = destination->PlacedFootprint;
			uint32_t bytes = src->format->bytes;

			VkBufferImageCopy region{};
			region.bufferOffset = footprint.Offset + z * footprint.Footprint.RowPitch * footprint.Footprint.Height +
				y * footprint.Footprint.RowPitch + x * bytes;
			region.bufferRowLength = footprint.Footprint.RowPitch / bytes;
			region.bufferImageHeight = footprint.Footprint.Height;
			region.imageSubresource = src->Subresource(source->SubresourceIndex);
			region.imageOffset = srcOffset;
			region.imageExtent = extentOf(src, source->SubresourceIndex);
			vk.vkCmdCopyImageToBuffer(cmd, src->image, Layout(src), dst->buffer, 1, &region);
		}
		else
		{
			VkImageCopy region{};
			region.srcSubresource = src->Subresource(source->SubresourceIndex);
			region.srcOffset = srcOffset;
			region.dstSubresource = dst->Subresource(destination->SubresourceIndex);
			region.dstOffset = dstOffset;
			region.extent = extentOf(src, source->SubresourceIndex);
			vk.vkCmdCopyImage(cmd, src->image, Layout(src), dst->image, Layout(dst), 1, &region);
		}
	}

	void CommandList::CopyResource(CommandList* self, ID3D12Resource* destination, ID3D12Resource* source)
	{
		auto cmd = self->Record();
		auto& vk = self->device->vk;
		auto dst = As<Resource>(destination);
		auto src = As<Resource>(source);
		if (self->route.slot == dst || self->route.slot == src)
			self->RestoreOutput();
		self->Hold(dst);
		self->Hold(src);
		self->device->unflushed |= VK_ACCESS_TRANSFER_WRITE_BIT;

		if (src->buffer)
		{
			self->KeepSplat(dst);
			self->KeepSplat(src);
			VkBufferCopy region{ 0, 0, std::min(src->desc.Width, dst->desc.Width) };
			vk.vkCmdCopyBuffer(cmd, src->buffer, dst->buffer, 1, &region);
			return;
		}

		// Depth to color: directly where the device has VK_KHR_maintenance8's copies, else through a buffer
		if (Aspect(src->format->vk) != Aspect(dst->format->vk))
		{
			auto device = self->device;
			if (device->depthColorCopies)
			{
				VkImageCopy region{};
				region.srcSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1 };
				region.dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
				region.extent = { (uint32_t)dst->desc.Width, dst->desc.Height, 1 };
				vk.vkCmdCopyImage(cmd, src->image, Layout(src), dst->image, Layout(dst), 1, &region);
				return;
			}

			VkDeviceSize size = dst->desc.Width * dst->desc.Height * dst->format->bytes;

			if (!dst->bounce)
			{
				VkBufferCreateInfo info{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
				info.size = size;
				info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
				vk.vkCreateBuffer(device->handle, &info, nullptr, &dst->bounce);

				VkMemoryRequirements reqs;
				vk.vkGetBufferMemoryRequirements(device->handle, dst->bounce, &reqs);
				uint8_t* mapped;
				dst->bounceMemory = device->Allocate(reqs.size, D3D12_HEAP_TYPE_DEFAULT, reqs.memoryTypeBits, &mapped);
				vk.vkBindBufferMemory(device->handle, dst->bounce, dst->bounceMemory, 0);
			}

			VkBufferImageCopy region{};
			region.imageSubresource = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1 };
			region.imageExtent = { (uint32_t)dst->desc.Width, dst->desc.Height, 1 };
			vk.vkCmdCopyImageToBuffer(cmd, src->image, Layout(src), dst->bounce, 1, &region);
			Barrier(device, cmd);
			device->unflushed |= VK_ACCESS_TRANSFER_WRITE_BIT;
			region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
			vk.vkCmdCopyBufferToImage(cmd, dst->bounce, dst->image, Layout(dst), 1, &region);
			return;
		}

		std::vector<VkImageCopy> regions;
		for (uint32_t mip = 0; mip < std::min(src->mips, dst->mips); mip++)
		{
			VkImageCopy region{};
			region.srcSubresource = { Aspect(src->format->vk), mip, 0, std::min(src->layers, dst->layers) };
			region.dstSubresource = { Aspect(dst->format->vk), mip, 0, region.srcSubresource.layerCount };
			region.extent = { std::max(1u, (uint32_t)src->desc.Width >> mip), std::max(1u, src->desc.Height >> mip),
				src->desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? std::max(1u, (uint32_t)src->desc.DepthOrArraySize >> mip) : 1u };
			regions.push_back(region);
		}

		vk.vkCmdCopyImage(cmd, src->image, Layout(src), dst->image, Layout(dst), (uint32_t)regions.size(), regions.data());
	}

	void** CommandList::VTable()
	{
		static void** vtable = BuildVTable("ID3D12GraphicsCommandList", D3D12Vtables::GraphicsCommandListMethods,
			CommonMethods,
			{ METHOD(CommandList, GetType), METHOD(CommandList, Close), METHOD(CommandList, Reset), METHOD(CommandList, SetPipelineState),
				METHOD(CommandList, SetDescriptorHeaps), METHOD(CommandList, SetComputeRootSignature),
				METHOD(CommandList, SetComputeRootDescriptorTable), METHOD(CommandList, SetComputeRoot32BitConstant),
				METHOD(CommandList, SetComputeRoot32BitConstants), METHOD(CommandList, SetComputeRootConstantBufferView),
				METHOD(CommandList, SetComputeRootShaderResourceView),
				METHOD(CommandList, SetComputeRootUnorderedAccessView),
				METHOD(CommandList, Dispatch), METHOD(CommandList, ResourceBarrier), METHOD(CommandList, CopyBufferRegion),
				METHOD(CommandList, CopyTextureRegion), METHOD(CommandList, CopyResource),
				METHOD(CommandList, ClearUnorderedAccessViewUint), METHOD(CommandList, EndQuery),
				METHOD(CommandList, ResolveQueryData), METHOD(CommandList, WriteBufferImmediate) });
		return vtable;
	}

	// Queues
	struct CommandQueue : Object
	{
		static inline const IID Iids[] = { __uuidof(IUnknown), __uuidof(ID3D12Object), __uuidof(ID3D12DeviceChild),
			__uuidof(ID3D12Pageable), __uuidof(ID3D12CommandQueue) };
		static void** VTable();

		// The lists already recorded into the game's command buffer, which runs after anything recorded before it
		static void STDMETHODCALLTYPE ExecuteCommandLists(CommandQueue*, UINT, ID3D12CommandList* const*) {}

		static HRESULT STDMETHODCALLTYPE Signal(CommandQueue*, ID3D12Fence* fence, UINT64 value)
		{
			return Fence::Signal(As<Fence>(fence), value);
		}

		// Timestamps count in steps of the device's timestampPeriod nanoseconds
		static HRESULT STDMETHODCALLTYPE GetTimestampFrequency(CommandQueue* self, UINT64* frequency)
		{
			const float period = self->device->properties.limits.timestampPeriod;
			if (period <= 0.0f)
				return E_FAIL;

			*frequency = UINT64(1e9 / period + 0.5);
			return S_OK;
		}
	};

	void** CommandQueue::VTable()
	{
		static void** vtable = BuildVTable("ID3D12CommandQueue", D3D12Vtables::CommandQueueMethods, CommonMethods,
			{ METHOD(CommandQueue, ExecuteCommandLists), METHOD(CommandQueue, Signal),
				METHOD(CommandQueue, GetTimestampFrequency) });
		return vtable;
	}

	constexpr uint32_t SpirvMagic = 0x07230203;
	constexpr uint32_t MatrixSubgroupSize = 32;

	// The passes of XeFG that the dll has its own versions of (TunedOptical.inl, TunedWarp.inl, TunedSplat.inl), by their DXIL's size and
	// FNV-1a 64 hash. For what packed, normal and full say, see PipelineState
	struct KnownOptical
	{
		enum Pass { Warp, Composition, Splat } pass;
		size_t size;
		uint64_t hash;
		bool packed, normal, full;
	};
	constexpr KnownOptical KnownOpticals[] = {
		{ KnownOptical::Warp, 42068, 0x650b97d5a03a5927, false, false, false },
		{ KnownOptical::Warp, 42068, 0xeb22e9f2b50412ad, false, true, false },
		{ KnownOptical::Warp, 38888, 0x237a19e6b6f21bfc, false, false, true },
		{ KnownOptical::Warp, 41888, 0x0e500914f10bb805, true, false, false },
		{ KnownOptical::Warp, 41888, 0x34de9edabd9d6241, true, true, false },
		{ KnownOptical::Warp, 38704, 0x3a472f124f694e8a, true, false, true },
		{ KnownOptical::Composition, 6108, 0x1213971ea7ad8726, false, false, false },
		{ KnownOptical::Composition, 6032, 0xd18d9634b80ffd65, true, false, false },
		{ KnownOptical::Splat, 4004, 0x93ba36c35641a467, false, false, false },
	};
	const KnownOptical* FindOptical(const D3D12_SHADER_BYTECODE& bytecode)
	{
		if (std::ranges::none_of(KnownOpticals, [&](const KnownOptical& k) { return k.size == bytecode.BytecodeLength; }))
			return nullptr;
		uint64_t hash = 0xcbf29ce484222325ull;
		for (size_t i = 0; i < bytecode.BytecodeLength; ++i)
			hash = (hash ^ static_cast<const uint8_t*>(bytecode.pShaderBytecode)[i]) * 0x100000001b3ull;
		const auto* known = std::ranges::find_if(KnownOpticals,
			[&](const KnownOptical& k) { return k.size == bytecode.BytecodeLength && k.hash == hash; });
		return known == std::end(KnownOpticals) ? nullptr : known;
	}

	bool IsSpirv(const D3D12_SHADER_BYTECODE& bytecode)
	{
		return bytecode.BytecodeLength >= 20 && bytecode.BytecodeLength % 4 == 0 &&
			*static_cast<const uint32_t*>(bytecode.pShaderBytecode) == SpirvMagic;
	}

	// The copies at both ends of the port's U-Net on CUDA kernels: the port's too, though they come as DXIL
	bool IsCudaCopy(const D3D12_SHADER_BYTECODE& bytecode)
	{
		const auto is = [&](std::span<const uint8_t> blob)
			{ return bytecode.BytecodeLength == blob.size() && !memcmp(bytecode.pShaderBytecode, blob.data(), blob.size()); };
		return is(PortCudaIn) || is(PortCudaOut) || is(PortCudaHalfIn) || is(PortCudaHalfOut);
	}

	// The bindings of one of the dll's own SPIR-V kernels. Those are written against a root signature: binding N of
	// set 0 is root parameter N (a root descriptor or a table of one descriptor) and the push constants are its root
	// constants
	bool Reflect(std::span<const uint32_t> spirv, const RootSignature& rootSignature, std::vector<Binding>& bindings)
	{
		constexpr uint32_t OpTypeInt = 21, OpTypeImage = 25, OpTypePointer = 32, OpVariable = 59, OpDecorate = 71,
			DecorationBinding = 33, UniformConstant = 0, Uniform = 2, StorageBuffer = 12;

		struct Image
		{
			uint32_t sampledType, sampled;
		};

		std::map<uint32_t, uint32_t> bindingOf, pointees; // variable to binding, pointer type to its type
		std::map<uint32_t, IntegerSign> ints;
		std::map<uint32_t, Image> images;
		std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> variables; // id, pointer type, storage class
		for (size_t i = 5; i < spirv.size() && spirv[i] >> 16 && i + (spirv[i] >> 16) <= spirv.size(); i += spirv[i] >> 16)
		{
			const uint32_t op = spirv[i] & 0xFFFF, words = spirv[i] >> 16;
			if (op == OpDecorate && words == 4 && spirv[i + 2] == DecorationBinding)
				bindingOf[spirv[i + 1]] = spirv[i + 3];
			else if (op == OpTypeInt && words == 4)
				ints[spirv[i + 1]] = spirv[i + 3] ? IntegerSign::Signed : IntegerSign::Unsigned;
			else if (op == OpTypeImage && words >= 9)
				images[spirv[i + 1]] = { spirv[i + 2], spirv[i + 7] };
			else if (op == OpTypePointer && words == 4)
				pointees[spirv[i + 1]] = spirv[i + 3];
			else if (op == OpVariable && words >= 4)
				variables.emplace_back(spirv[i + 2], spirv[i + 1], spirv[i + 3]);
		}

		for (auto [variable, pointer, storageClass] : variables)
		{
			auto binding = bindingOf.find(variable);
			if (binding == bindingOf.end())
				continue;

			if (binding->second >= rootSignature.parameters.size())
			{
				Log::Error("D3D12OnVk: binding {} of a kernel isn't a root parameter", binding->second);
				return false;
			}

			Binding b{ binding->second, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, binding->second, 0, VK_NULL_HANDLE,
				VK_IMAGE_VIEW_TYPE_2D };
			if (storageClass == Uniform)
			{
				b.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
			}
			else if (storageClass == UniformConstant)
			{
				auto image = images.find(pointees[pointer]);
				if (image == images.end())
				{
					Log::Error("D3D12OnVk: binding {} of a kernel is neither a buffer nor an image", binding->second);
					return false;
				}

				// 2: a storage image, else read through texelFetch
				b.type = image->second.sampled == 2 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
				if (auto sign = ints.find(image->second.sampledType); sign != ints.end())
					b.sign = sign->second;
			}
			else if (storageClass != StorageBuffer)
			{
				continue;
			}

			const auto& parameter = rootSignature.parameters[binding->second];
			b.write = b.type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
				(b.type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER && parameter.type != D3D12_ROOT_PARAMETER_TYPE_SRV);
			bindings.push_back(b);
		}

		return true;
	}

	// The device's methods
	struct DeviceMethods
	{
		static HRESULT STDMETHODCALLTYPE CreateCommandQueue(Device* self, const D3D12_COMMAND_QUEUE_DESC*, REFIID riid,
			void** out)
		{
			return Return(New<CommandQueue>(self), riid, out);
		}

		static HRESULT STDMETHODCALLTYPE CreateCommandAllocator(Device* self, D3D12_COMMAND_LIST_TYPE, REFIID riid, void** out)
		{
			return Return(New<CommandAllocator>(self), riid, out);
		}

		static HRESULT STDMETHODCALLTYPE CreateCommandList(Device* self, UINT, D3D12_COMMAND_LIST_TYPE,
			ID3D12CommandAllocator* allocator, ID3D12PipelineState* state, REFIID riid, void** out)
		{
			auto list = New<CommandList>(self);
			list->allocator = As<CommandAllocator>(allocator);
			Object::AddRef(list->allocator);
			list->Begin();
			list->pipeline = As<PipelineState>(state);
			return Return(list, riid, out);
		}

		static HRESULT STDMETHODCALLTYPE CheckFeatureSupport(Device*, D3D12_FEATURE feature, void* data, UINT size)
		{
			switch (feature)
			{
			case D3D12_FEATURE_D3D12_OPTIONS:
			{
				if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS))
					return E_INVALIDARG;

				auto options = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS*>(data);
				*options = {};
				options->TypedUAVLoadAdditionalFormats = TRUE;
				options->ResourceBindingTier = D3D12_RESOURCE_BINDING_TIER_3;
				options->ResourceHeapTier = D3D12_RESOURCE_HEAP_TIER_2;
				return S_OK;
			}
			case D3D12_FEATURE_D3D12_OPTIONS3:
			{
				if (size != sizeof(D3D12_FEATURE_DATA_D3D12_OPTIONS3))
					return E_INVALIDARG;

				auto options = static_cast<D3D12_FEATURE_DATA_D3D12_OPTIONS3*>(data);
				*options = {};
				options->WriteBufferImmediateSupportFlags = D3D12_COMMAND_LIST_SUPPORT_FLAG_DIRECT | D3D12_COMMAND_LIST_SUPPORT_FLAG_COMPUTE;
				return S_OK;
			}
			case D3D12_FEATURE_SHADER_MODEL:
			{
				if (size != sizeof(D3D12_FEATURE_DATA_SHADER_MODEL))
					return E_INVALIDARG;

				auto model = static_cast<D3D12_FEATURE_DATA_SHADER_MODEL*>(data);
				model->HighestShaderModel = std::min(model->HighestShaderModel, D3D_SHADER_MODEL_6_6);
				return S_OK;
			}
			default:
				Log::Debug("D3D12OnVk: CheckFeatureSupport({}) isn't supported", (int)feature);
				return E_INVALIDARG;
			}
		}

		static HRESULT STDMETHODCALLTYPE CreateDescriptorHeap(Device* self, const D3D12_DESCRIPTOR_HEAP_DESC* desc,
			REFIID riid, void** out)
		{
			auto heap = New<DescriptorHeap>(self);
			heap->descriptors.resize(desc->NumDescriptors);
			return Return(heap, riid, out);
		}

		static UINT STDMETHODCALLTYPE GetDescriptorHandleIncrementSize(Device*, D3D12_DESCRIPTOR_HEAP_TYPE)
		{
			return sizeof(Descriptor);
		}

		static HRESULT STDMETHODCALLTYPE CreateRootSignature(Device* self, UINT, const void* blob, SIZE_T size, REFIID riid,
			void** out)
		{
			Microsoft::WRL::ComPtr<ID3D12VersionedRootSignatureDeserializer> deserializer;
			const D3D12_VERSIONED_ROOT_SIGNATURE_DESC* versioned = nullptr;

			if (FAILED(D3D12CreateVersionedRootSignatureDeserializer(blob, size, IID_PPV_ARGS(&deserializer))) ||
				FAILED(deserializer->GetRootSignatureDescAtVersion(D3D_ROOT_SIGNATURE_VERSION_1_1, &versioned)))
			{
				Log::Error("D3D12OnVk: can't read a root signature");
				return E_INVALIDARG;
			}

			auto& desc = versioned->Desc_1_1;
			auto rs = New<RootSignature>(self);

			for (UINT p = 0; p < desc.NumParameters; p++)
			{
				auto& in = desc.pParameters[p];
				RootParameter parameter{ in.ParameterType };

				if (in.ParameterType == D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE)
				{
					uint32_t offset = 0;
					for (UINT r = 0; r < in.DescriptorTable.NumDescriptorRanges; r++)
					{
						auto& range = in.DescriptorTable.pDescriptorRanges[r];
						if (range.OffsetInDescriptorsFromTableStart != D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND)
							offset = range.OffsetInDescriptorsFromTableStart;

						parameter.ranges.push_back({ range.RangeType, range.NumDescriptors, range.BaseShaderRegister,
							range.RegisterSpace, offset });
						offset += range.NumDescriptors;
					}
				}
				else if (in.ParameterType == D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS)
				{
					parameter.space = in.Constants.RegisterSpace;
					parameter.reg = in.Constants.ShaderRegister;
					parameter.words = in.Constants.Num32BitValues;
					parameter.wordOffset = rs->rootWords;
					rs->rootWords += parameter.words;
				}
				else
				{
					parameter.space = in.Descriptor.RegisterSpace;
					parameter.reg = in.Descriptor.ShaderRegister;
				}

				rs->parameters.push_back(std::move(parameter));
			}

			for (UINT s = 0; s < desc.NumStaticSamplers; s++)
			{
				auto& sampler = desc.pStaticSamplers[s];
				auto edge = sampler;
				edge.AddressU = edge.AddressV = edge.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
				rs->samplers.push_back({ sampler.RegisterSpace, sampler.ShaderRegister, CreateSampler(self, sampler),
					CreateSampler(self, edge) });
			}

			return Return(rs, riid, out);
		}

		static HRESULT STDMETHODCALLTYPE CreateComputePipelineState(Device* self,
			const D3D12_COMPUTE_PIPELINE_STATE_DESC* desc, REFIID riid, void** out)
		{
			auto& vk = self->vk;
			Translation translation{ As<RootSignature>(desc->pRootSignature), self->storageBuffers };
			std::vector<uint32_t> spirv;

			// The dll's own kernels come as SPIR-V, everything else is DXIL
			const bool own = IsSpirv(desc->CS);
			if (own)
			{
				spirv.assign(static_cast<const uint32_t*>(desc->CS.pShaderBytecode),
					static_cast<const uint32_t*>(desc->CS.pShaderBytecode) + desc->CS.BytecodeLength / 4);
				if (!Reflect(spirv, *translation.rootSignature, translation.bindings))
					return E_INVALIDARG;
			}
			else
			{
				// XeFG's flow upsample and stem become the dll's (NetworkPort::Replacement), which take XeFG's root
				// signatures
				const auto replacement = WaveMatrix::InScope() ?
					NetworkPort::Replacement(reinterpret_cast<ID3D12Device*>(self), desc->CS.pShaderBytecode,
						desc->CS.BytecodeLength) : std::span<const uint8_t>{};
				const bool replaced = !replacement.empty() &&
					Translate(self, { replacement.data(), replacement.size() }, translation, spirv);
				if (!replacement.empty() && !replaced)
					NetworkPort::ReplacementFailed(replacement, "the dll's shader can't be translated");

				if (!replaced && !Translate(self, desc->CS, translation, spirv))
					return E_INVALIDARG;
			}

			auto pso = New<PipelineState>(self);
			pso->own = own || IsCudaCopy(desc->CS);
			pso->size = own ? 0 : uint32_t(desc->CS.BytecodeLength);
			bool exactWarp = false;
			// Only XeFG's unmodified warps and compositions can use optical composition.
			if (const auto* known = own ? nullptr : FindOptical(desc->CS))
			{
				pso->finalComposition = known->pass == KnownOptical::Composition;
				exactWarp = known->pass == KnownOptical::Warp;
				pso->splat = known->pass == KnownOptical::Splat;
				pso->packed = known->packed, pso->normal = known->normal, pso->full = known->full;
			}
			pso->otherWarp = !own && !exactWarp && std::ranges::any_of(KnownOpticals, [&](const KnownOptical& k)
				{ return k.pass == KnownOptical::Warp && k.size == desc->CS.BytecodeLength; });
			pso->bindings = std::move(translation.bindings);
			pso->rootWords = translation.rootSignature->rootWords;
			for (auto& parameter : translation.rootSignature->parameters)
				pso->rootDescriptors.push_back(parameter.IsRootDescriptor());

			std::vector<VkDescriptorSetLayoutBinding> bindings;
			for (auto& b : pso->bindings)
				bindings.push_back({ b.binding, b.type, b.count, VK_SHADER_STAGE_COMPUTE_BIT, b.sampler ? &b.sampler : nullptr });

			VkDescriptorSetLayoutCreateInfo setInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
			setInfo.bindingCount = (uint32_t)bindings.size();
			setInfo.pBindings = bindings.data();
			const char* creating = "vkCreateDescriptorSetLayout";
			VkResult result = vk.vkCreateDescriptorSetLayout(self->handle, &setInfo, nullptr, &pso->setLayout);

			VkPushConstantRange pushConstants{ VK_SHADER_STAGE_COMPUTE_BIT, 0, pso->rootWords * 4 };
			VkPipelineLayoutCreateInfo layoutInfo{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
			layoutInfo.setLayoutCount = 1;
			layoutInfo.pSetLayouts = &pso->setLayout;
			layoutInfo.pushConstantRangeCount = pso->rootWords ? 1 : 0;
			layoutInfo.pPushConstantRanges = &pushConstants;
			if (result == VK_SUCCESS)
				creating = "vkCreatePipelineLayout", result = vk.vkCreatePipelineLayout(self->handle, &layoutInfo, nullptr, &pso->layout);

			VkShaderModuleCreateInfo moduleInfo{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
			moduleInfo.codeSize = spirv.size() * 4;
			moduleInfo.pCode = spirv.data();
			VkShaderModule module = VK_NULL_HANDLE;
			if (result == VK_SUCCESS)
				creating = "vkCreateShaderModule", result = vk.vkCreateShaderModule(self->handle, &moduleInfo, nullptr, &module);

			// The dll's kernels are written for a subgroup size: the 32 invocations a 16x16x16 matrix is spread over, the
			// dot product kernels' own
			VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroupSize{
				VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr,
				own ? NetworkPort::SubgroupSize(desc->CS.pShaderBytecode) : 0 };

			VkComputePipelineCreateInfo pipelineInfo{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
			pso->warp = exactWarp || pso->otherWarp;
			pipelineInfo.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, own ? &subgroupSize : nullptr,
				own ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0u,
				VK_SHADER_STAGE_COMPUTE_BIT, module, "main" }; // dxil-spirv's entry point, whatever the DXIL called it
			pipelineInfo.layout = pso->layout;
			if (result == VK_SUCCESS)
			{
				creating = "vkCreateComputePipelines";
				result = vk.vkCreateComputePipelines(self->handle, self->pipelineCache, 1, &pipelineInfo, nullptr, &pso->pipeline);
				if (result == VK_SUCCESS && own && self->dots.radvRdna2 && NetworkPort::AcoKernel(desc->CS.pShaderBytecode))
					Log::Info("ACO RDNA2: network kernel ({} bytes)", desc->CS.BytecodeLength);
			}
			vk.vkDestroyShaderModule(self->handle, module, nullptr);

			if (result != VK_SUCCESS)
			{
				Log::Error("D3D12OnVk: {} error {}", creating, (int)result);
				Object::Release(pso);
				return E_FAIL;
			}

			// Prepare at PSO creation so changing the checkbox never compiles a warp mid-frame.
			// Not for the outputs that this one isn't.
			const bool expected = !self->outputBits || pso->packed == (self->outputBits == 8);
			// 8-bit outputs: the warp that goes with the composition is the rewritten one, which writes the same
			if (self->opticalSupported && expected && ((exactWarp && !pso->packed) || pso->finalComposition) &&
				!CreateOpticalPipeline(*pso, *translation.rootSignature, spirv))
				Log::Warn("Optical warp: using original shader for {}B, optical variant unavailable", desc->CS.BytecodeLength);
			if (self->fastWarpSupported && expected && exactWarp && !CreateFastWarp(*pso, *translation.rootSignature))
				Log::Warn("Rewritten warp unavailable, using XeFG's");
			if (self->fastWarpSupported && self->opticalSupported && pso->splat && !CreateColumnSplat(*pso, *translation.rootSignature))
				Log::Warn("Faster splat unavailable, using XeFG's");

			// The port knows XeFG's network shaders by their bytecode
			if (!own && WaveMatrix::InScope())
			{
				NetworkPort::OnPipeline(reinterpret_cast<ID3D12PipelineState*>(pso), desc->pRootSignature,
					desc->CS.pShaderBytecode, desc->CS.BytecodeLength);
			}

			return Return(pso, riid, out);
		}

		static void STDMETHODCALLTYPE CreateConstantBufferView(Device* self, const D3D12_CONSTANT_BUFFER_VIEW_DESC* desc,
			D3D12_CPU_DESCRIPTOR_HANDLE handle)
		{
			Descriptor& d = DescriptorAt(handle.ptr);
			d = {};

			uint64_t offset = 0;
			auto resource = desc ? self->FindAddress(desc->BufferLocation, offset) : nullptr;
			if (!resource)
				return;

			d.kind = Descriptor::Buffer;
			d.resource = resource;
			d.buffer = { resource->buffer, offset, desc->SizeInBytes };
		}

		static void STDMETHODCALLTYPE CreateShaderResourceView(Device*, ID3D12Resource* resource,
			const D3D12_SHADER_RESOURCE_VIEW_DESC* desc, D3D12_CPU_DESCRIPTOR_HANDLE handle)
		{
			Descriptor& d = DescriptorAt(handle.ptr);
			d = {};

			auto r = As<Resource>(resource);
			if (!r)
				return;

			d.resource = r;

			if (r->buffer)
			{
				auto& buffer = desc->Buffer;
				BufferDescriptor(d, r, desc->Format, buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride,
					buffer.Flags & D3D12_BUFFER_SRV_FLAG_RAW);
				return;
			}

			ViewKey key{ VK_IMAGE_VIEW_TYPE_2D, r->format->vk, 0, r->mips, 0, 1 };
			UINT mapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;

			if (desc)
			{
				mapping = desc->Shader4ComponentMapping;

				// A depth image is read through a view of its own format, its depth aspect: the DXGI formats D3D12
				// reads depth through (R32_FLOAT, R24_UNORM_X8_TYPELESS, ..) would be color views here
				if (desc->Format != DXGI_FORMAT_UNKNOWN && !IsDepth(r->format->vk))
				{
					auto format = FindFormat(desc->Format);
					if (!format)
						return;

					key.format = format->vk;
				}

				switch (desc->ViewDimension)
				{
				case D3D12_SRV_DIMENSION_TEXTURE2D:
					key.baseMip = desc->Texture2D.MostDetailedMip;
					key.mips = desc->Texture2D.MipLevels;
					break;
				case D3D12_SRV_DIMENSION_TEXTURE2DARRAY:
					key.type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
					key.baseMip = desc->Texture2DArray.MostDetailedMip;
					key.mips = desc->Texture2DArray.MipLevels;
					key.baseLayer = desc->Texture2DArray.FirstArraySlice;
					key.layers = desc->Texture2DArray.ArraySize;
					break;
				case D3D12_SRV_DIMENSION_TEXTURE3D:
					key.type = VK_IMAGE_VIEW_TYPE_3D;
					key.baseMip = desc->Texture3D.MostDetailedMip;
					key.mips = desc->Texture3D.MipLevels;
					break;
				default:
					Log::Error("D3D12OnVk: SRV dimension {} isn't supported", (int)desc->ViewDimension);
					return;
				}
			}
			else if (r->desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D)
			{
				key.type = VK_IMAGE_VIEW_TYPE_3D;
			}

			if (key.mips == UINT_MAX)
				key.mips = r->mips - key.baseMip;

			key.components = { Swizzle(mapping, 0), Swizzle(mapping, 1), Swizzle(mapping, 2), Swizzle(mapping, 3) };
			d.kind = Descriptor::Image;
			d.key = key;
			d.imageView = r->ImageView(key);
		}

		static void STDMETHODCALLTYPE CreateUnorderedAccessView(Device*, ID3D12Resource* resource, ID3D12Resource*,
			const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc, D3D12_CPU_DESCRIPTOR_HANDLE handle)
		{
			Descriptor& d = DescriptorAt(handle.ptr);
			d = {};

			auto r = As<Resource>(resource);
			if (!r)
				return;

			d.resource = r;

			if (r->buffer)
			{
				auto& buffer = desc->Buffer;
				BufferDescriptor(d, r, desc->Format, buffer.FirstElement, buffer.NumElements, buffer.StructureByteStride,
					buffer.Flags & D3D12_BUFFER_UAV_FLAG_RAW);
				return;
			}

			ViewKey key{ VK_IMAGE_VIEW_TYPE_2D, r->format->vk, 0, 1, 0, 1 };

			if (desc)
			{
				if (desc->Format != DXGI_FORMAT_UNKNOWN)
				{
					auto format = FindFormat(desc->Format);
					if (!format)
						return;

					key.format = format->vk;
				}

				switch (desc->ViewDimension)
				{
				case D3D12_UAV_DIMENSION_TEXTURE2D:
					key.baseMip = desc->Texture2D.MipSlice;
					break;
				case D3D12_UAV_DIMENSION_TEXTURE2DARRAY:
					key.type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
					key.baseMip = desc->Texture2DArray.MipSlice;
					key.baseLayer = desc->Texture2DArray.FirstArraySlice;
					key.layers = desc->Texture2DArray.ArraySize;
					break;
				case D3D12_UAV_DIMENSION_TEXTURE3D:
					key.type = VK_IMAGE_VIEW_TYPE_3D;
					key.baseMip = desc->Texture3D.MipSlice;
					break;
				default:
					Log::Error("D3D12OnVk: UAV dimension {} isn't supported", (int)desc->ViewDimension);
					return;
				}
			}

			key.components = {};
			d.kind = Descriptor::Image;
			d.key = key;
			d.imageView = r->ImageView(key);
		}

		static D3D12_RESOURCE_ALLOCATION_INFO* STDMETHODCALLTYPE GetResourceAllocationInfo(Device* self,
			D3D12_RESOURCE_ALLOCATION_INFO* info, UINT, UINT count, const D3D12_RESOURCE_DESC* descs)
		{
			*info = { 0, D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT };

			for (UINT i = 0; i < count; i++)
			{
				VkMemoryRequirements2 reqs{ VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2 };
				auto& vk = self->vk;
				VkResult result = VK_SUCCESS;

				// Devices created below Vulkan 1.3 can't query without an object, so one is created and destroyed
				if (descs[i].Dimension == D3D12_RESOURCE_DIMENSION_BUFFER)
				{
					auto create = BufferCreateInfo(self, descs[i]);
					VkDeviceBufferMemoryRequirements query{ VK_STRUCTURE_TYPE_DEVICE_BUFFER_MEMORY_REQUIREMENTS, nullptr, &create };
					VkBuffer buffer;
					if (vk.vkGetDeviceBufferMemoryRequirements)
						vk.vkGetDeviceBufferMemoryRequirements(self->handle, &query, &reqs);
					else if ((result = vk.vkCreateBuffer(self->handle, &create, nullptr, &buffer)) == VK_SUCCESS)
					{
						vk.vkGetBufferMemoryRequirements(self->handle, buffer, &reqs.memoryRequirements);
						vk.vkDestroyBuffer(self->handle, buffer, nullptr);
					}
				}
				else
				{
					auto format = ResourceFormat(descs[i]);
					if (!format)
					{
						*info = { UINT64_MAX, 0 };
						return info;
					}

					auto create = ImageCreateInfo(descs[i], format);
					VkDeviceImageMemoryRequirements query{ VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS, nullptr, &create };
					VkImage image;
					if (vk.vkGetDeviceImageMemoryRequirements)
						vk.vkGetDeviceImageMemoryRequirements(self->handle, &query, &reqs);
					else if ((result = vk.vkCreateImage(self->handle, &create, nullptr, &image)) == VK_SUCCESS)
					{
						vk.vkGetImageMemoryRequirements(self->handle, image, &reqs.memoryRequirements);
						vk.vkDestroyImage(self->handle, image, nullptr);
					}
				}

				if (result != VK_SUCCESS)
				{
					*info = { UINT64_MAX, 0 };
					return info;
				}

				UINT64 alignment = std::max<UINT64>(reqs.memoryRequirements.alignment, D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT);
				info->Alignment = std::max(info->Alignment, alignment);
				info->SizeInBytes = (info->SizeInBytes + alignment - 1) / alignment * alignment +
					(reqs.memoryRequirements.size + alignment - 1) / alignment * alignment;
			}

			return info;
		}

		static HRESULT STDMETHODCALLTYPE CreateCommittedResource(Device* self, const D3D12_HEAP_PROPERTIES* properties,
			D3D12_HEAP_FLAGS, const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES, const D3D12_CLEAR_VALUE*, REFIID riid,
			void** out)
		{
			VkMemoryRequirements reqs;
			auto type = HeapType(*properties);
			auto resource = CreateResource(self, *desc, reqs);
			if (!resource)
				return E_INVALIDARG;

			resource->memory = self->Allocate(reqs.size, type, reqs.memoryTypeBits, &resource->mapped);
			if (!resource->memory || !BindMemory(resource, resource->memory, 0))
			{
				Object::Release(resource);
				return E_OUTOFMEMORY;
			}

			// D3D12 hands out committed resources zeroed
			if (resource->mapped)
			{
				memset(resource->mapped, 0, (size_t)reqs.size);
			}
			else if (resource->buffer)
			{
				std::scoped_lock lock(self->mutex);
				self->unfilled.push_back(resource);
			}

			return Return(resource, riid, out);
		}

		static HRESULT STDMETHODCALLTYPE CreateHeap(Device* self, const D3D12_HEAP_DESC* desc, REFIID riid, void** out)
		{
			auto heap = New<Heap>(self);
			heap->desc = *desc;
			heap->memory = self->Allocate(desc->SizeInBytes, HeapType(desc->Properties), ~0u, &heap->mapped);
			if (!heap->memory)
			{
				Object::Release(heap);
				return E_OUTOFMEMORY;
			}

			return Return(heap, riid, out);
		}

		static HRESULT STDMETHODCALLTYPE CreatePlacedResource(Device* self, ID3D12Heap* heap, UINT64 offset,
			const D3D12_RESOURCE_DESC* desc, D3D12_RESOURCE_STATES, const D3D12_CLEAR_VALUE*, REFIID riid, void** out)
		{
			auto h = As<Heap>(heap);
			VkMemoryRequirements reqs;
			auto resource = CreateResource(self, *desc, reqs);
			if (!resource)
				return E_INVALIDARG;

			Object::AddRef(h);
			resource->heap = h;
			resource->heapOffset = offset;
			resource->heapSize = reqs.size;
			resource->mapped = h->mapped ? h->mapped + offset : nullptr;

			uint32_t type = self->MemoryType(HeapType(h->desc.Properties), ~0u);
			if (!(reqs.memoryTypeBits & (1u << type)) || offset % reqs.alignment || !BindMemory(resource, h->memory, offset))
			{
				Log::Error("D3D12OnVk: can't place a resource at {} of a heap", offset);
				Object::Release(resource);
				return E_INVALIDARG;
			}

			return Return(resource, riid, out);
		}

		static HRESULT STDMETHODCALLTYPE CreateFence(Device* self, UINT64 value, D3D12_FENCE_FLAGS, REFIID riid, void** out)
		{
			auto fence = New<Fence>(self);
			fence->completed = value;
			return Return(fence, riid, out);
		}

		static HRESULT STDMETHODCALLTYPE CreateQueryHeap(Device* self, const D3D12_QUERY_HEAP_DESC* desc, REFIID riid,
			void** out)
		{
			if (desc->Type != D3D12_QUERY_HEAP_TYPE_TIMESTAMP || !self->properties.limits.timestampComputeAndGraphics)
				return E_NOTIMPL;

			auto heap = New<QueryHeap>(self);
			VkQueryPoolCreateInfo info{ VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, nullptr, 0, VK_QUERY_TYPE_TIMESTAMP,
				desc->Count };
			if (self->vk.vkCreateQueryPool(self->handle, &info, nullptr, &heap->pool) != VK_SUCCESS)
			{
				Object::Release(heap);
				return E_OUTOFMEMORY;
			}

			return Return(heap, riid, out);
		}

		static void STDMETHODCALLTYPE GetCopyableFootprints(Device*, const D3D12_RESOURCE_DESC* desc, UINT first, UINT count,
			UINT64 baseOffset, D3D12_PLACED_SUBRESOURCE_FOOTPRINT* layouts, UINT* rowCounts, UINT64* rowSizes, UINT64* total)
		{
			const Format* format = desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ? nullptr : ResourceFormat(*desc);
			uint32_t mips = desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ? 1 : MipCount(*desc);
			UINT64 offset = baseOffset;

			for (UINT i = 0; i < count; i++)
			{
				uint32_t mip = (first + i) % mips;
				uint32_t width = std::max(1u, (uint32_t)desc->Width >> mip);
				uint32_t height = std::max(1u, desc->Height >> mip);
				uint32_t depth = desc->Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D ? std::max(1u, (uint32_t)desc->DepthOrArraySize >> mip) : 1u;
				UINT64 rowSize = format ? (UINT64)width * format->bytes : desc->Width;
				UINT rowPitch = (UINT)((rowSize + D3D12_TEXTURE_DATA_PITCH_ALIGNMENT - 1) & ~(UINT64)(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT - 1));

				offset = (offset + D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT - 1) & ~(UINT64)(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT - 1);
				if (layouts)
					layouts[i] = { offset, { format ? desc->Format : DXGI_FORMAT_UNKNOWN, width, height, depth, rowPitch } };
				if (rowCounts)
					rowCounts[i] = height;
				if (rowSizes)
					rowSizes[i] = rowSize;

				offset += (UINT64)rowPitch * (height * depth - 1) + rowSize;
			}

			if (total)
				*total = offset - baseOffset;
		}

		static LUID* STDMETHODCALLTYPE GetAdapterLuid(Device* self, LUID* luid)
		{
			*luid = self->luid;
			return luid;
		}

		// The game's queue reports a lost device to the game, nothing here does
		static HRESULT STDMETHODCALLTYPE GetDeviceRemovedReason(Device*) { return S_OK; }

		static HRESULT STDMETHODCALLTYPE SetResidencyPriority(Device*, UINT, ID3D12Pageable* const*,
			const D3D12_RESIDENCY_PRIORITY*) { return S_OK; }
	};

	void** Device::VTable()
	{
		static void** vtable = BuildVTable("ID3D12Device", D3D12Vtables::DeviceMethods, CommonMethods,
			{ METHOD(DeviceMethods, CreateCommandQueue), METHOD(DeviceMethods, CreateCommandAllocator),
				METHOD(DeviceMethods, CreateCommandList), METHOD(DeviceMethods, CheckFeatureSupport),
				METHOD(DeviceMethods, CreateDescriptorHeap), METHOD(DeviceMethods, GetDescriptorHandleIncrementSize),
				METHOD(DeviceMethods, CreateRootSignature), METHOD(DeviceMethods, CreateComputePipelineState),
				METHOD(DeviceMethods, CreateConstantBufferView), METHOD(DeviceMethods, CreateShaderResourceView),
				METHOD(DeviceMethods, CreateUnorderedAccessView), METHOD(DeviceMethods, GetResourceAllocationInfo),
				METHOD(DeviceMethods, CreateCommittedResource), METHOD(DeviceMethods, CreateHeap),
				METHOD(DeviceMethods, CreatePlacedResource), METHOD(DeviceMethods, CreateFence),
				METHOD(DeviceMethods, CreateQueryHeap),
				METHOD(DeviceMethods, GetCopyableFootprints), METHOD(DeviceMethods, GetAdapterLuid),
				METHOD(DeviceMethods, GetDeviceRemovedReason), METHOD(DeviceMethods, SetResidencyPriority) });
		return vtable;
	}
} // namespace

namespace
{
	// The feature struct of VK_EXT_cooperative_matrix_maintenance1, which the Vulkan headers here don't have yet
	struct CooperativeMatrixMaintenance1Features
	{
		VkStructureType sType = static_cast<VkStructureType>(1000659000);
		void* pNext = nullptr;
		VkBool32 cooperativeMatrixProperties2 = VK_FALSE;
		VkBool32 cooperativeMatrixReductions = VK_FALSE;
		VkBool32 cooperativeMatrixConversions = VK_FALSE;
		VkBool32 cooperativeMatrixPerElementOperations = VK_FALSE;
		VkBool32 cooperativeMatrixGetCoordinate = VK_FALSE;
	};

	// The GPU lists the device extension
	bool HasExtension(const Vk& vk, VkPhysicalDevice physicalDevice, const char* name)
	{
		if (!vk.vkEnumerateDeviceExtensionProperties)
			return false;

		uint32_t count = 0;
		vk.vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &count, nullptr);
		std::vector<VkExtensionProperties> extensions(count);
		vk.vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &count, extensions.data());
		extensions.resize(count);
		return std::ranges::any_of(extensions, [name](const VkExtensionProperties& e)
			{ return strcmp(e.extensionName, name) == 0; });
	}

	// What the network port's kernels need of the GPU: VK_KHR_cooperative_matrix with 16x16x16 matrices of signed bytes
	// summed into 32-bit integers, VK_EXT_cooperative_matrix_maintenance1's element coordinates and compute shaders of
	// full 32-invocation subgroups.
	// ponytail: like integer dot products, assumes the game's device enabled what the GPU has (OptiScaler does that for
	// cooperative matrices). AMD's driver answers the maintenance features without listing the extension, and takes
	// its SPIR-V either way, so the features decide
	bool HasCooperativeMatrices(Device* device)
	{
		auto& vk = device->vk;
		char setting[8]{};
		if (GetEnvironmentVariableA("DLSSG_TO_XEFG_COOPERATIVE_MATRIX", setting, sizeof(setting)) && setting[0] == '0')
			return false;

		if (!vk.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR ||
			!HasExtension(vk, device->physicalDevice, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME))
			return false;

		CooperativeMatrixMaintenance1Features maintenance;
		VkPhysicalDeviceCooperativeMatrixFeaturesKHR matrices{
			VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, &maintenance };
		VkPhysicalDeviceVulkan13Features features13{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &matrices };
		VkPhysicalDeviceFeatures2 features{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &features13 };
		vk.vkGetPhysicalDeviceFeatures2(device->physicalDevice, &features);
		if (!matrices.cooperativeMatrix || !maintenance.cooperativeMatrixGetCoordinate || !features13.subgroupSizeControl ||
			!features13.computeFullSubgroups)
			return false;

		VkPhysicalDeviceVulkan11Properties properties11{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES };
		VkPhysicalDeviceVulkan13Properties properties13{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES,
			&properties11 };
		VkPhysicalDeviceProperties2 properties{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &properties13 };
		vk.vkGetPhysicalDeviceProperties2(device->physicalDevice, &properties);
		if (properties13.minSubgroupSize > MatrixSubgroupSize || properties13.maxSubgroupSize < MatrixSubgroupSize ||
			!(properties13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
			!(properties11.subgroupSupportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT) ||
			properties.properties.limits.maxComputeSharedMemorySize < 32768) // the kernels' sums and staged inputs
			return false;

		uint32_t count = 0;
		vk.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(device->physicalDevice, &count, nullptr);
		std::vector<VkCooperativeMatrixPropertiesKHR> shapes(count,
			{ VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR });
		vk.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR(device->physicalDevice, &count, shapes.data());
		shapes.resize(count);
		return std::ranges::any_of(shapes, [](const VkCooperativeMatrixPropertiesKHR& s)
			{
				return s.MSize == 16 && s.NSize == 16 && s.KSize == 16 && s.AType == VK_COMPONENT_TYPE_SINT8_KHR &&
					s.BType == VK_COMPONENT_TYPE_SINT8_KHR && s.CType == VK_COMPONENT_TYPE_SINT32_KHR &&
					s.ResultType == VK_COMPONENT_TYPE_SINT32_KHR && s.scope == VK_SCOPE_SUBGROUP_KHR;
			});
	}

} // namespace

// AMD's GPUs are told apart by what their ISA has, not by name: GFX11 on (RDNA3, RDNA4) accelerates mixed-signedness
// dot products, the older ones don't; of those, RADV has ray tracing from GFX10.3 (RDNA2) on, and the one other GPU
// with its instructions (GFX1013) has no dot products. On AMD's Windows driver RDNA2 goes by PCI device id, like on
// D3D12 there: Llpc's kernels took 22% less time than XeFG's shaders on an RX 6600. By FakeMichau (his builds 34 and 37, 3e12da8 and
// 5ce0216)
D3D12OnVk::DotSupport D3D12OnVk::GpuDotProducts(PFN_vkGetInstanceProcAddr getInstanceProcAddr, VkInstance instance,
	VkPhysicalDevice physicalDevice)
{
	Vk vk;
	vk.LoadInstance(getInstanceProcAddr, instance);
	if (!vk.vkGetPhysicalDeviceFeatures2 || !vk.vkGetPhysicalDeviceProperties2)
		return {};

	VkPhysicalDeviceVulkan13Features features13{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
	VkPhysicalDeviceFeatures2 features{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &features13 };
	vk.vkGetPhysicalDeviceFeatures2(physicalDevice, &features);

	VkPhysicalDeviceVulkan11Properties properties11{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES };
	VkPhysicalDeviceVulkan13Properties properties13{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES,
		&properties11 };
	VkPhysicalDeviceDriverProperties driver{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES, &properties13 };
	VkPhysicalDeviceProperties2 properties{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &driver };
	vk.vkGetPhysicalDeviceProperties2(physicalDevice, &properties);

	const bool amd = RealVendor::VulkanVendor(driver.driverID, properties.properties.vendorID) == RealVendor::Amd;
	const bool gfx11 = amd && properties13.integerDotProduct4x8BitPackedMixedSignednessAccelerated;
	const bool radv = driver.driverID == VK_DRIVER_ID_MESA_RADV, windows = driver.driverID == VK_DRIVER_ID_AMD_PROPRIETARY;
	const bool radvRdna2 = amd && !gfx11 && radv && HasExtension(vk, physicalDevice, VK_KHR_RAY_QUERY_EXTENSION_NAME);
	const bool rdna2 = radvRdna2 || (amd && !gfx11 && windows && WaveMatrix::IsRdna2(properties.properties.deviceID));
	const bool usable = properties13.integerDotProduct4x8BitPackedSignedAccelerated && features13.subgroupSizeControl &&
		features13.computeFullSubgroups && (properties13.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
		(properties11.subgroupSupportedOperations & VK_SUBGROUP_FEATURE_BALLOT_BIT);
	auto support = DotSettings(usable, rdna2, gfx11 ? 64 : 32, properties13.minSubgroupSize, properties13.maxSubgroupSize);
	support.radvRdna2 = radvRdna2;
	if (support.dots == DotProducts::Usable && gfx11 && radv)
		support.dots = DotProducts::Fallback;
	return support;
}

D3D12OnVk::DotSupport D3D12OnVk::DotSettings(bool usable, bool rdna2, uint32_t size, uint32_t minSize, uint32_t maxSize)
{
	char setting[8]{};
	const bool set = GetEnvironmentVariableA("DLSSG_TO_XEFG_DOT", setting, sizeof(setting)) != 0;
	char wave[8]{};
	if (GetEnvironmentVariableA("DLSSG_TO_XEFG_DOT_WAVE", wave, sizeof(wave)) && (!strcmp(wave, "32") ||
		!strcmp(wave, "64")))
		size = wave[0] == '6' ? 64 : 32;
	size = std::clamp(size, minSize, (std::max)(minSize, maxSize));

	if (!usable || (set && setting[0] == '0') || (size != 32 && size != 64))
		return {};

	const bool preferred = (set && setting[0] == '1') || rdna2;
	return { preferred ? DotProducts::Preferred : DotProducts::Usable, size };
}

ID3D12Device* D3D12OnVk::CreateDevice(const DeviceInfo& info)
{
	auto device = New<Device>(nullptr);
	auto& vk = device->vk;
	vk.Load(info.getInstanceProcAddr, info.instance, info.device, info.getDeviceProcAddr);
	device->physicalDevice = info.physicalDevice;
	device->handle = info.device;

	if (!vk.vkCreateComputePipelines || !vk.vkGetPhysicalDeviceProperties2 || !vk.vkGetPhysicalDeviceFeatures2)
	{
		Log::Error("D3D12OnVk: can't load the device's Vulkan functions");
		Object::Release(device);
		return nullptr;
	}

	vk.vkGetPhysicalDeviceMemoryProperties(info.physicalDevice, &device->memoryProperties);

	VkPhysicalDeviceDriverProperties driver{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES };
	VkPhysicalDeviceIDProperties id{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES, &driver };
	VkPhysicalDeviceProperties2 properties{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id };
	vk.vkGetPhysicalDeviceProperties2(info.physicalDevice, &properties);
	device->properties = properties.properties;
	// What the GPU is, not what it's made to look like: Auto took an RX 7900 GRE for an NVIDIA GPU with D4R, whose Vulkan layer has
	// VK_NVX_binary_import too, and ended on XeFG's shaders. Its deviceID stays the made up one, which is none of AMD's
	device->properties.vendorID = RealVendor::VulkanVendor(driver.driverID, properties.properties.vendorID);
	if (device->properties.vendorID != properties.properties.vendorID)
		Log::Info("D3D12OnVk: the GPU says it's PCI {:04X}:{:04X}, but its driver is of vendor {:04X}", properties.properties.vendorID,
			properties.properties.deviceID, device->properties.vendorID);
	device->storageBuffers = device->properties.limits.minStorageBufferOffsetAlignment <= 4;
	// In Vulkan games TunedSharpQuads.comp leaves columns of black pixels where something moves (Indiana Jones on an RX 6600 with AMD's
	// Windows driver; reported in DOOM: The Dark Ages too). FakeMichau's own pass is reported clean there. RADV's code for it is right
	device->vkd3d = info.vkd3d;
	device->sharpAlone = !info.vkd3d && driver.driverID != VK_DRIVER_ID_MESA_RADV;
	device->fuseDots = device->properties.vendorID == 0x1002;
	device->depthColorCopies = info.depthColorCopies;
	if (id.deviceLUIDValid)
		memcpy(&device->luid, id.deviceLUID, sizeof(LUID));

	// vkGetDeviceProcAddr returns no 1.3 core functions for a device created below 1.3, which then can't use the
	// feature unless it enabled VK_KHR_shader_integer_dot_product
	// ponytail: assumes a 1.3 device enabled the feature when the GPU has it, and ignores the extension on older ones
	VkPhysicalDeviceVulkan12Features features12{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES };
	VkPhysicalDeviceVulkan13Features features13{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &features12 };
	VkPhysicalDeviceFeatures2 features{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &features13 };
	vk.vkGetPhysicalDeviceFeatures2(info.physicalDevice, &features);
	device->integerDotProduct = features13.shaderIntegerDotProduct && vk.vkGetDeviceImageMemoryRequirements;

	device->halfFloats = features12.shaderFloat16 && (info.halfFloats || driver.driverID == VK_DRIVER_ID_MESA_RADV);

	// For DXIL shaders using Device scope, see Translate
	// ponytail: like integer dot products, assumes the device enabled the memory model when the GPU has it
	device->vulkanMemoryModel = features12.vulkanMemoryModel;

	VkPipelineCacheCreateInfo cacheInfo{ VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
	vk.vkCreatePipelineCache(info.device, &cacheInfo, nullptr, &device->pipelineCache);

	device->cooperativeMatrices = HasCooperativeMatrices(device);
	// ponytail: like integer dot products, assumes the device enabled the subgroup size control the GPU has
	if (device->integerDotProduct)
		device->dots = GpuDotProducts(info.getInstanceProcAddr, info.instance, info.physicalDevice);
	// vkd3d-proton enables shaderInt16. Whether a game's device did can't be asked: RADV has run them so far, on other
	// drivers nobody has tried
	device->shortIntegers = features.features.shaderInt16 && (info.vkd3d || driver.driverID == VK_DRIVER_ID_MESA_RADV);
	// Nothing in these kernels goes by the GPU or by its subgroups' size
	// ponytail: like integer dot products, assumes the device enabled the features the GPU has
	VkPhysicalDeviceVulkan13Properties sizes{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES };
	VkPhysicalDeviceVulkan11Properties subgroups{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES, &sizes };
	VkPhysicalDeviceProperties2 more{ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &subgroups };
	vk.vkGetPhysicalDeviceProperties2(info.physicalDevice, &more);
	// Its kernels are for subgroups of 32, which AMD's GPUs before RDNA don't have
	device->llpc = (driver.driverID == VK_DRIVER_ID_AMD_PROPRIETARY || driver.driverID == VK_DRIVER_ID_AMD_OPEN_SOURCE) &&
		sizes.minSubgroupSize <= 32 && sizes.maxSubgroupSize >= 32;
	if (device->llpc)
		device->dots.subgroupSize = 32;
	device->opticalSupported = device->properties.apiVersion >= VK_API_VERSION_1_3 &&
		device->properties.limits.maxPushConstantsSize >= (std::max)(MapWords, 51u) * 4 && device->integerDotProduct &&
		features.features.shaderStorageImageExtendedFormats && features.features.shaderStorageImageWriteWithoutFormat;
	device->fastWarpSupported = device->opticalSupported; // the menu has both or none
	device->wideSubgroups = sizes.minSubgroupSize >= 32 && (subgroups.subgroupSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
		(subgroups.subgroupSupportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT);
	// Each thread of the compositions goes its own way, and in subgroups of 32 fewer of them wait for the others'. Only on RDNA2, where it's
	// measured: the first of AMD's with shading rates, and without the mixed signedness of RDNA3. The others, as their driver chooses
	if (device->properties.vendorID == 0x1002 && HasExtension(vk, info.physicalDevice, VK_KHR_FRAGMENT_SHADING_RATE_EXTENSION_NAME) &&
		!sizes.integerDotProduct4x8BitPackedMixedSignednessAccelerated && features13.subgroupSizeControl &&
		(sizes.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) && sizes.minSubgroupSize <= 32 && sizes.maxSubgroupSize >= 32)
		device->compositionThreads = 32;

	// See D3D12OnVk::CudaKernels
	const bool nvidia = device->properties.vendorID == 0x10DE;
	const bool listed = HasExtension(vk, info.physicalDevice, VK_NVX_BINARY_IMPORT_EXTENSION_NAME);
	const bool commands = vk.vkCreateCuModuleNVX && vk.vkCreateCuFunctionNVX && vk.vkDestroyCuFunctionNVX &&
		vk.vkDestroyCuModuleNVX && vk.vkCmdCuLaunchKernelNVX && vk.vkGetBufferDeviceAddress;
	device->cudaKernels = nvidia && listed && features12.bufferDeviceAddress && commands &&
		info.cudaKernels != DeviceInfo::Enabled::No;

	using enum D3D12OnVk::DotProducts;
	const auto dots = device->dots.dots;
	Log::Info("D3D12OnVk: device on {}, integer dot product: {}, int8 cooperative matrices: {}, the network port's int8 "
		"dot products: {}", device->properties.deviceName, device->integerDotProduct, device->cooperativeMatrices,
		dots == None ? "no" : std::format("{}, subgroups of {}", dots == Preferred ? "preferred" :
			dots == Fallback ? "by default after the matrix kernels" : "usable", device->dots.subgroupSize));
	Log::Info("D3D12OnVk: CUDA kernels (VK_NVX_binary_import): {}. NVIDIA GPU: {}, extension listed: {}, "
		"bufferDeviceAddress: {}, commands resolved: {}, enabled on the device: {}", device->cudaKernels, nvidia, listed,
		features12.bufferDeviceAddress != 0, commands, info.cudaKernels == DeviceInfo::Enabled::Yes ? "yes, its creator says"
		: info.cudaKernels == DeviceInfo::Enabled::No ? "no, its creator says" : "not known, the commands have to say");
	return reinterpret_cast<ID3D12Device*>(device);
}

ID3D12GraphicsCommandList* D3D12OnVk::WrapCommandBuffer(ID3D12Device* device, VkCommandBuffer commandBuffer)
{
	auto list = New<CommandList>(As<Device>(device));
	list->cmd = commandBuffer;
	list->device->NextPoolSlot();
	list->device->current = commandBuffer;
	return reinterpret_cast<ID3D12GraphicsCommandList*>(list);
}

bool D3D12OnVk::IsDevice(ID3D12Device* device) { return *reinterpret_cast<void***>(device) == Device::VTable(); }

bool D3D12OnVk::HalfFloats(ID3D12Device* device) { return IsDevice(device) && As<Device>(device)->halfFloats; }

uint32_t D3D12OnVk::VendorId(ID3D12Device* device) { return IsDevice(device) ? As<Device>(device)->properties.vendorID : 0; }

uint32_t D3D12OnVk::PciIds(ID3D12Device* device)
{
	return IsDevice(device) ? VendorId(device) << 16 | (As<Device>(device)->properties.deviceID & 0xFFFF) : 0;
}

bool D3D12OnVk::CooperativeMatrices(ID3D12Device* device) { return IsDevice(device) && As<Device>(device)->cooperativeMatrices; }

D3D12OnVk::DotProducts D3D12OnVk::IntegerDotProducts(ID3D12Device* device)
{
	return IsDevice(device) ? As<Device>(device)->dots.dots : DotProducts::None;
}

bool D3D12OnVk::ShortIntegers(ID3D12Device* device) { return IsDevice(device) && As<Device>(device)->shortIntegers; }

bool D3D12OnVk::OwnPasses(ID3D12Device* device) { return IsDevice(device) && As<Device>(device)->fastWarpSupported; }

bool D3D12OnVk::Rdna2Aco(ID3D12Device* device)
{
	if (!IsDevice(device))
		return false;
	const auto& dots = As<Device>(device)->dots;
	return dots.radvRdna2 && dots.dots != DotProducts::None && dots.subgroupSize == 32;
}

bool D3D12OnVk::Llpc(ID3D12Device* device) { return IsDevice(device) && As<Device>(device)->llpc; }

uint32_t D3D12OnVk::DotSubgroupSize(ID3D12Device* device) { return IsDevice(device) ? As<Device>(device)->dots.subgroupSize : 32; }

void D3D12OnVk::ReleaseHeld(ID3D12Device* device)
{
	for (uint32_t i = 0; i < Device::PoolRing; i++)
		As<Device>(device)->NextPoolSlot();
}

bool D3D12OnVk::CudaKernels(ID3D12Device* device) { return IsDevice(device) && As<Device>(device)->cudaKernels; }

void* D3D12OnVk::CreateCudaKernel(ID3D12Device* device, const void* module, size_t size, const char* name,
	uint32_t threads)
{
	auto self = As<Device>(device);
	auto& vk = self->vk;
	if (!self->cudaKernels)
		return nullptr;

	auto kernel = new CudaKernel{ VK_NULL_HANDLE, VK_NULL_HANDLE, threads };
	VkCuModuleCreateInfoNVX moduleInfo{ VK_STRUCTURE_TYPE_CU_MODULE_CREATE_INFO_NVX, nullptr, size, module };
	VkResult result = vk.vkCreateCuModuleNVX(self->handle, &moduleInfo, nullptr, &kernel->module);
	if (result == VK_SUCCESS)
	{
		VkCuFunctionCreateInfoNVX functionInfo{ VK_STRUCTURE_TYPE_CU_FUNCTION_CREATE_INFO_NVX, nullptr, kernel->module, name };
		result = vk.vkCreateCuFunctionNVX(self->handle, &functionInfo, nullptr, &kernel->function);
		if (result != VK_SUCCESS)
			vk.vkDestroyCuModuleNVX(self->handle, kernel->module, nullptr);
	}

	if (result != VK_SUCCESS)
	{
		Log::Warn("D3D12OnVk: creating the CUDA kernel {} failed, Vulkan error {} from its {}", name, (int)result,
			kernel->module ? "function" : "module");
		delete kernel;
		return nullptr;
	}

	return kernel;
}

void D3D12OnVk::DestroyCudaKernel(ID3D12Device* device, void* kernel)
{
	auto self = As<Device>(device);
	auto k = static_cast<CudaKernel*>(kernel);
	self->vk.vkDestroyCuFunctionNVX(self->handle, k->function, nullptr);
	self->vk.vkDestroyCuModuleNVX(self->handle, k->module, nullptr);
	delete k;
}

void D3D12OnVk::LaunchCudaKernel(ID3D12GraphicsCommandList* list, void* kernel, uint32_t gridX, uint32_t gridY,
	std::span<const uint64_t> arguments)
{
	auto self = As<CommandList>(list);
	const auto& k = *static_cast<CudaKernel*>(kernel);
	if (self->OpticalLaunch(k, gridX, gridY, arguments))
		return;

	// The UAV barriers the caller has around a launch find nothing left to do
	const VkCommandBuffer launched = self->device->launched;
	auto cmd = self->Record();
	if (launched != cmd) // else the one after the launch before, or a later one of Record's, is all that this one needs
		FullBarrier(self->device, cmd);
	Launch(self->device, cmd, k, gridX, gridY, arguments);
	FullBarrier(self->device, cmd);
	self->device->launched = cmd;
}

bool D3D12OnVk::IsResource(ID3D12Resource* resource) { return *reinterpret_cast<void***>(resource) == Resource::VTable(); }

uint64_t D3D12OnVk::KernelAddress(ID3D12Resource* buffer)
{
	auto resource = As<Resource>(buffer);
	auto device = resource->device;
	if (!resource->kernelAddress && resource->buffer && device->cudaKernels)
	{
		VkBufferDeviceAddressInfo info{ VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, resource->buffer };
		resource->kernelAddress = device->vk.vkGetBufferDeviceAddress(device->handle, &info);
	}

	return resource->kernelAddress;
}

ID3D12Resource* D3D12OnVk::WrapImage(ID3D12Device* device, VkImage image, VkFormat format,
	const D3D12_RESOURCE_DESC& desc, std::function<VkImageLayout(D3D12_RESOURCE_STATES)> layout)
{
	if (desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D)
		return nullptr;

	auto wrapped = WrapImage(device, image, format, (uint32_t)desc.Width, desc.Height,
		(desc.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) != 0);
	if (!wrapped)
		return nullptr;

	auto resource = As<Resource>(wrapped);
	resource->desc.SampleDesc = desc.SampleDesc;
	resource->desc.Flags |= desc.Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE;
	resource->ownerLayout = std::move(layout);
	return wrapped;
}

bool D3D12OnVk::SameImage(ID3D12Resource* a, ID3D12Resource* b)
{
	return a && b && As<Resource>(a)->image == As<Resource>(b)->image;
}

bool D3D12OnVk::CaptureViewsReady(D3D12_CPU_DESCRIPTOR_HANDLE first)
{
	const auto* views = &DescriptorAt(first.ptr);
	for (uint32_t i = 0; i < 3; ++i)
		if (views[i].kind != Descriptor::Image || !views[i].imageView)
			return false;
	return true;
}

bool D3D12OnVk::PrepareCapture(ID3D12Resource* source, ID3D12Resource* output)
{
	// No transition on the two game images. Query the actual layouts the owner supplied.
	auto src = As<Resource>(source), dst = As<Resource>(output);
	if (!src->ownerLayout || !dst->ownerLayout || src->borrowed || dst->borrowed ||
		dst->ownerLayout(D3D12_RESOURCE_STATE_UNORDERED_ACCESS) != VK_IMAGE_LAYOUT_GENERAL)
		return false;
	auto layout = src->ownerLayout(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
	if (layout != VK_IMAGE_LAYOUT_GENERAL && layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
		return false;
	src->layout = layout;
	return true;
}

void D3D12OnVk::BeginMfgOutput(ID3D12GraphicsCommandList* list, ID3D12Resource* slot, ID3D12Resource* output)
{
	auto self = As<CommandList>(list);
	auto src = As<Resource>(slot), dst = As<Resource>(output);
	self->route = {};
	if (!self->allocator && !src->external && dst->external && dst->ownerLayout && !dst->borrowed &&
		dst->ownerLayout(D3D12_RESOURCE_STATE_UNORDERED_ACCESS) == VK_IMAGE_LAYOUT_GENERAL &&
		src->format->vk == dst->format->vk && src->image != dst->image &&
		src->desc.Width == dst->desc.Width && src->desc.Height == dst->desc.Height &&
		src->layers == 1 && src->mips == 1 && dst->layout == VK_IMAGE_LAYOUT_GENERAL)
		self->route = { src, dst };
}

bool D3D12OnVk::EndMfgOutput(ID3D12GraphicsCommandList* list)
{
	auto self = As<CommandList>(list);
	self->FlushOptical();
	const bool written = self->route.written;
	self->route = {};
	return written;
}

void D3D12OnVk::RestoreLayouts(ID3D12GraphicsCommandList* list)
{
	auto self = As<CommandList>(list);
	std::vector<Resource*> borrowed;
	{
		std::scoped_lock lock(self->device->mutex);
		borrowed.swap(self->device->borrowed);
	}

	if (borrowed.empty())
		return;

	std::vector<VkImageMemoryBarrier> images;
	for (Resource* resource : borrowed)
	{
		const VkImageLayout to = resource->ownerLayout(resource->state);
		if (resource->layout != to)
			images.push_back(ImageBarrier(resource->image, Aspect(resource->format->vk), resource->layout, to));

		resource->layout = to;
		resource->borrowed = false;
	}

	FullBarrier(self->device, self->Record(), images);

	for (Resource* resource : borrowed)
		Object::Release(resource);
}

ID3D12Resource* D3D12OnVk::WrapImage(ID3D12Device* device, VkImage image, VkFormat format, uint32_t width,
	uint32_t height, bool unorderedAccess)
{
	auto f = FindFormat(format);
	if (!f)
	{
		Log::Error("D3D12OnVk: unsupported Vulkan format {}", (int)format);
		return nullptr;
	}

	auto resource = New<Resource>(As<Device>(device));
	resource->external = true;
	resource->image = image;
	resource->format = f;
	resource->desc = { D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, width, height, 1, 1, f->dxgi, { 1, 0 },
		D3D12_TEXTURE_LAYOUT_UNKNOWN };

	// Only the depth of a depth/stencil image is ever copied, so it passes for a plain depth image
	if (format == VK_FORMAT_D32_SFLOAT_S8_UINT)
		resource->desc.Format = DXGI_FORMAT_D32_FLOAT;

	if (unorderedAccess)
		resource->desc.Flags |= D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;

	if (IsDepth(format))
		resource->desc.Flags |= D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;

	return reinterpret_cast<ID3D12Resource*>(resource);
}

void D3D12OnVk::SkipWaits(ID3D12GraphicsCommandList* list, bool on)
{
	auto self = As<CommandList>(list);
	auto& waits = self->device->waits;
	if (!on && waits.on)
	{
		self->FlushOptical();
		Settle(self->device, self->cmd);
		// Whether it does anything with this game and settings, for the log
		static std::atomic<uint32_t> last = ~0u, lines = 0;
		const uint32_t now = waits.asked << 16 | waits.skipped;
		if (last.exchange(now) != now && lines++ < 8)
			Log::Info("Skip unneeded waits: {} passes of an evaluation ran beside the ones before, {} barriers were left for later",
				waits.skipped, waits.asked);
	}
	waits.Begin(on && !capturing);
}

void D3D12OnVk::MotionGrid(ID3D12GraphicsCommandList* list, uint32_t width, uint32_t height, bool columnSplat)
{
	auto device = As<CommandList>(list)->device;
	if (auto* owner = device->opticalOwner)
		owner->FlushOptical(); // a warp still held may need the splat it goes with
	device->grid = { capturing ? 0 : width, capturing ? 0 : height };
	// Nothing reads a splat in another evaluation than its own
	auto& columns = device->columns;
	columns.on = columnSplat;
	columns.clear = columns.reading = false;
	// Nothing in the last evaluation took it back
	if (columns.splatted)
		columns.undone = 0;
	columns.splatted = nullptr;
	if (width && !columnSplat)
		columns.undone = 0, columns.sharpMapped = false;
}

void D3D12OnVk::ExpectOutput(ID3D12Device* device, DXGI_FORMAT format)
{
	if (IsDevice(device))
		As<Device>(device)->outputBits = format == DXGI_FORMAT_R10G10B10A2_UNORM || format == DXGI_FORMAT_R10G10B10A2_TYPELESS ? 10 : 8;
}

void D3D12OnVk::CleanUi(ID3D12GraphicsCommandList* list, uint64_t pair, ID3D12Resource* older, ID3D12Resource* newer)
{
	auto& device = *As<CommandList>(list)->device;
	device.uiPair = pair;
	device.uiBare[0] = older && newer ? As<Resource>(older) : nullptr;
	device.uiBare[1] = older && newer ? As<Resource>(newer) : nullptr;
}

bool D3D12OnVk::OnVkd3d(ID3D12Device* device) { return IsDevice(device) && As<Device>(device)->vkd3d; }
bool D3D12OnVk::SharpAlone(ID3D12Device* device) { return IsDevice(device) && As<Device>(device)->sharpAlone; }

bool D3D12OnVk::ColumnsForMap(ID3D12GraphicsCommandList* list, D3D12_GPU_DESCRIPTOR_HANDLE splat, uint32_t width, uint32_t height, bool able)
{
	auto self = As<CommandList>(list);
	auto* device = self->device;
	auto& columns = device->columns;
	const Descriptor& d = DescriptorAt(splat.ptr);
	const bool view = (d.kind == Descriptor::Buffer || d.kind == Descriptor::TexelBuffer) && d.buffer.range != VK_WHOLE_SIZE;
	if (columns.splatted)
	{
		columns.reading = able && view && d.resource == columns.splatted && d.buffer.offset == columns.offset && width == columns.width &&
			height == columns.height && d.buffer.range >= columns.Bytes(width, height);
		if (!columns.reading)
			self->UndoColumns();
		return columns.reading;
	}

	// Where the next ones can be
	const bool usable = able && view && !(d.buffer.offset % device->properties.limits.minStorageBufferOffsetAlignment) &&
		d.buffer.range >= columns.Bytes(width, height);
	columns.buffer = usable ? d.resource : nullptr;
	columns.offset = d.buffer.offset, columns.range = d.buffer.range;
	columns.mapped = columns.sharpMapped = usable;
	return false;
}

bool D3D12OnVk::ColumnsReady(ID3D12Device* device)
{
	if (!IsDevice(device))
		return false;
	const auto& columns = As<Device>(device)->columns;
	return columns.sharpMapped && columns.undone < Device::Columns::MostUndone;
}

bool D3D12OnVk::SharpComposition(ID3D12GraphicsCommandList* list, ID3D12PipelineState* composition, uint32_t uiMode, bool debug)
{
	if (!list || !composition || *reinterpret_cast<void***>(list) != CommandList::VTable())
		return false;
	auto self = As<CommandList>(list);
	auto& o = self->optical;
	// The same as OpticalDispatch asks of a composition by quads. It has the last word, and if it says no after all this one doesn't
	// say yes again
	if (self->steps.empty() || self->device->sharpFailed || self->device->sharpAlone || !Plugin::options.opticalCompose ||
		Plugin::options.profile || capturing || !o.mapSet || !o.tensor || !o.splat.buffer || debug)
		return false;
	const auto& pso = *As<PipelineState>(composition);
	if (uiMode == TunedMap::AddedInterface ? !pso.sharpFullHudless[1] : !pso.sharpComposition || (uiMode >= 2 && uiMode <= 5))
		return false;
	return o.sharp = true;
}

bool D3D12OnVk::OpticalUNet(ID3D12GraphicsCommandList* list)
{
	if (!list || *reinterpret_cast<void***>(list) != CommandList::VTable())
		return false;
	auto self = As<CommandList>(list);
	if (self->steps.size() != 1 || self->optical.unet)
		return false;
	self->optical.unet = true;
	return true;
}

void D3D12OnVk::FinishOptical(ID3D12GraphicsCommandList* list)
{
	if (list && *reinterpret_cast<void***>(list) == CommandList::VTable())
		As<CommandList>(list)->FlushOptical();
}

void D3D12OnVk::Capture(const Shot& shot, uint32_t slot, uint32_t slots, const std::filesystem::path& folder)
{
	auto& c = capture;
	if (!c.items.empty() && !shot.number && ++c.age >= FrameCapture::Wait)
	{
		c.Write(folder);
		c.Clear();
	}
	c.shot = shot, c.slot = slot, c.slots = slots;
	c.dispatch = 0, c.warped = false;
	capturing = shot.number != 0;
}

bool D3D12OnVk::CapturePending()
{
	return !capture.items.empty();
}
