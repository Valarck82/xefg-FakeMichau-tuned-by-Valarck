// Included inside D3D12OnVk.cpp after TunedOptical.inl. XeFG's warp (42068B, and its variants for other outputs, depths and motion
// vectors) rewritten for RDNA 2 (shaders/tuned/TunedWarp.comp),
// in place of XeFG's with the same descriptors and root constants. With "Optical warp in composition" it also goes by a motion map: a
// first dispatch does the search for the nearest motion vector once per cell of the game's motion vectors, and the warp
// (shaders/tuned/TunedWarpMap.comp) and the composition read the answer. None of the warp's four images is stored then.
#include "shaders/tuned/TunedMotionMapSpv.h"
#include "shaders/tuned/TunedWarpMapSpv.h"
#include "shaders/tuned/TunedWarpSpv.h"

// The kernel's own binding numbers and XeFG's registers behind them
struct WarpRegister
{
	uint32_t binding;
	D3D12_DESCRIPTOR_RANGE_TYPE range;
	uint32_t reg;
	VkDescriptorType type;
};

constexpr WarpRegister WarpRegisters[] = {
	{ 0, D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },  // the optical flow
	{ 8, D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 8, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER },  // the projected motion vectors
	{ 2, D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE },   // the two real frames
	{ 3, D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE },
	{ 4, D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE },   // the game's motion vectors and depth
	{ 5, D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 5, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE },
	{ 6, D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 6, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE },   // the threshold texture
	{ 20, D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE },  // the U-Net's input
	{ 21, D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE },  // the warps, by optical flow and by motion vectors
	{ 22, D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE },
	{ 23, D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 3, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE },
	{ 24, D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE },
	{ 41, D3D12_DESCRIPTOR_RANGE_TYPE_CBV, 2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER }, // the first layer's weights, scales and biases
	{ 42, D3D12_DESCRIPTOR_RANGE_TYPE_CBV, 3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER },
	{ 43, D3D12_DESCRIPTOR_RANGE_TYPE_CBV, 4, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER },
};
constexpr uint32_t WarpSampler = 30;
constexpr uint32_t WarpMaps = 27, WarpMapOutputs = 31; // the motion map's two images, as read and as written

// XeFG's images of the warps, which the pair with the motion map doesn't store
constexpr bool StoredWarp(const WarpRegister& r) { return r.range == D3D12_DESCRIPTOR_RANGE_TYPE_UAV && r.reg; }

// The binding of XeFG's warp that a register of the kernels takes its resource from. The kernels declare all of them, but some of XeFG's
// warps have no depth, since they don't search around a pixel, or no fourth image: the kernels don't touch the one that stands in for
// the depth, and the warp by motion vectors of the newer frame goes in the image that XeFG's leaves for one by optical flow, for the
// composition that doesn't need that one (OpticalDispatch)
const Binding* WarpSource(const PipelineState& pso, const RootSignature& rs, const WarpRegister& r)
{
	const bool depth = r.range == D3D12_DESCRIPTOR_RANGE_TYPE_SRV && r.reg == 5, fourth = r.range == D3D12_DESCRIPTOR_RANGE_TYPE_UAV && r.reg == 4;
	return RegisterBinding(pso, rs, r.range, pso.full && depth ? 4 : pso.packed && fourth ? 2 : r.reg);
}

// A kernel with its binding numbers replaced by the ones in the map. False if it uses one that isn't there
bool Rebind(std::span<const uint32_t> code, const std::map<uint32_t, uint32_t>& numbers, std::vector<uint32_t>& out)
{
	constexpr uint32_t Decorate = 71, BindingDecoration = 33;
	out.assign(code.begin(), code.end());
	for (size_t i = 5; i < out.size();)
	{
		const uint32_t n = out[i] >> 16;
		if (!n || n > out.size() - i)
			return false;
		if ((out[i] & 65535) == Decorate && n == 4 && out[i + 2] == BindingDecoration)
		{
			const auto number = numbers.find(out[i + 3]);
			if (number == numbers.end())
				return false;
			out[i + 3] = number->second;
		}
		i += n;
	}
	return true;
}

// The motion map's dispatch and the warp that goes by it, with a layout and descriptor sets of their own: XeFG's have no map
bool CreateMapWarp(PipelineState& pso)
{
	auto& vk = pso.device->vk;
	const auto handle = pso.device->handle;
	std::vector<VkDescriptorSetLayoutBinding> entries;
	for (const auto& r : WarpRegisters)
		if (!StoredWarp(r) || pso.fastOwn)
			entries.push_back({ r.binding, r.type, 1, VK_SHADER_STAGE_COMPUTE_BIT });
	for (uint32_t i = 0; i < 2; ++i)
	{
		entries.push_back({ WarpMaps + i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT });
		entries.push_back({ WarpMapOutputs + i, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT });
	}
	entries.push_back({ WarpSampler, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT });

	VkDescriptorSetLayoutCreateInfo setInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
	setInfo.bindingCount = uint32_t(entries.size());
	setInfo.pBindings = entries.data();
	if (vk.vkCreateDescriptorSetLayout(handle, &setInfo, nullptr, &pso.mapSet) != VK_SUCCESS)
		return false;
	const VkPushConstantRange words{ VK_SHADER_STAGE_COMPUTE_BIT, 0, 51 * 4 };
	VkPipelineLayoutCreateInfo info{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
	info.setLayoutCount = info.pushConstantRangeCount = 1;
	info.pSetLayouts = &pso.mapSet;
	info.pPushConstantRanges = &words;
	if (vk.vkCreatePipelineLayout(handle, &info, nullptr, &pso.mapLayout) != VK_SUCCESS)
		return false;
	const auto& gpu = pso.device->properties;
	const bool grouped = !pso.full && WaveMatrix::GroupedMotionMap((gpu.vendorID << 16) | (gpu.deviceID & 0xFFFF));
	const auto makeMap = [&](VkPipeline& pipeline, uint32_t columns)
	{
		if (grouped && CreateVariant(pso, pso.mapLayout, MotionMapGrouped, pipeline, { pso.normal, 0, columns }))
			return true;
		if (pso.normal || pso.full)
			return CreateVariant(pso, pso.mapLayout, MotionMapOthers, pipeline, { pso.normal, pso.full, columns });
		return columns ? CreateVariant(pso, pso.mapLayout, Rdna2MotionMapColumns, pipeline)
			: CreateVariant(pso, pso.mapLayout, Rdna2MotionMap, pipeline);
	};
	const bool maps = makeMap(pso.motionMap, 0) && makeMap(pso.columnMap, 1);
	return maps &&
		CreateVariant(pso, pso.mapLayout, Rdna2WarpMapHdr, pso.mapWarpHdr) &&
		CreateVariant(pso, pso.mapLayout, Rdna2WarpMap, pso.mapWarp);
}

// Every variant at the PSO's creation, so that the option never compiles anything while the game runs. The layout and
// the descriptor sets are the ones of XeFG's shader, but for the pair with the motion map. That one also goes where XeFG's buffers aren't
// bound as storage buffers (Device::storageBuffers)
bool CreateFastWarp(PipelineState& pso, const RootSignature& rs)
{
	std::map<uint32_t, uint32_t> numbers;
	bool storage = true;
	for (const auto& r : WarpRegisters)
	{
		const auto* b = WarpSource(pso, rs, r);
		const bool texels = b && r.type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER && b->type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
		storage = storage && !texels;
		if (!b || (b->type != r.type && !texels))
		{
			Log::Warn("Rewritten warp: register {} of type {} isn't bound as expected", r.reg, (int)r.range);
			return false;
		}
		numbers[r.binding] = b->binding;
	}
	for (const auto& b : pso.bindings)
		if (b.sampler)
		{
			numbers[WarpSampler] = b.binding;
			for (const auto& sampler : rs.samplers)
				if (sampler.sampler == b.sampler)
					pso.sampler = sampler.sampler, pso.edge = sampler.edge;
		}

	if (rs.rootWords != 51 || !numbers.contains(WarpSampler))
		return false;
	// With XeFG's layout where its buffers are what the kernels take, else with the map's, which then has the four images too
	pso.fastOwn = !storage;
	if (!CreateMapWarp(pso))
		Log::Warn("Rewritten warp: no motion map, the warps by motion vectors are stored");
	const auto layout = storage ? pso.layout : pso.mapLayout;
	if (!layout)
		return false;
	const auto create = [&](std::span<const uint32_t> code, VkPipeline& pipeline, std::initializer_list<uint32_t> constants = {})
	{
		std::vector<uint32_t> bound;
		return storage ? Rebind(code, numbers, bound) && CreateVariant(pso, layout, bound, pipeline, constants)
			: CreateVariant(pso, layout, code, pipeline, constants);
	};
	if (!pso.normal && !pso.full && !pso.packed)
		return create(Rdna2Warp, pso.fast) && create(Rdna2WarpMotion, pso.fastOptical);
	return create(WarpOthers, pso.fast, { pso.normal, pso.full, 1, pso.packed }) &&
		create(WarpOthers, pso.fastOptical, { pso.normal, pso.full, 0, pso.packed });
}

// The game's motion vectors and a cell of border on each side, for pixels that jitter takes there. The images only grow: a game
// with a dynamic resolution changes their size often
bool CreateMaps(PipelineState& pso, uint32_t width, uint32_t height)
{
	auto device = pso.device;
	if (pso.maps[0])
	{
		width = std::max(width, uint32_t(pso.maps[0]->desc.Width));
		height = std::max(height, pso.maps[0]->desc.Height);
	}
	constexpr DXGI_FORMAT formats[] = { DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R32G32_UINT };
	for (uint32_t i = 0; i < 2; ++i)
	{
		auto* image = CreateStorageImage(device, width, height, formats[i]);
		// The GPU may still be using the one before
		if (auto* old = std::exchange(pso.maps[i], image))
		{
			std::scoped_lock lock(device->mutex);
			device->held[device->poolSlot].push_back(old);
		}
	}
	return pso.maps[0] && pso.maps[1];
}

// The descriptors of the kernels that have a layout of their own, from the ones XeFG gave its warp. buffers: the place for two of them,
// which XeFG's warp may have as texel buffers. Empty if there's one they can't take
std::vector<VkWriteDescriptorSet> CommandList::OwnWarpWrites(VkDescriptorSet set, std::span<const VkWriteDescriptorSet> writes, bool stored,
	VkDescriptorBufferInfo (&buffers)[2])
{
	const auto& limits = device->properties.limits;
	std::vector<VkWriteDescriptorSet> updates;
	for (const auto& r : WarpRegisters)
	{
		if (!stored && StoredWarp(r))
			continue;
		const auto* b = WarpSource(*pipeline, *rootSignature, r);
		const auto write = std::ranges::find_if(writes, [&](const auto& x) { return b && x.dstBinding == b->binding; });
		if (write == writes.end())
			return {};
		auto& update = updates.emplace_back(*write);
		update.dstSet = set;
		update.dstBinding = r.binding;
		if (b->type != r.type)
		{
			if (pipeline->rootDescriptors[b->parameter] || !tables[b->parameter])
				return {};
			auto& info = buffers[r.reg ? 1 : 0];
			info = DescriptorAt(tables[b->parameter] + b->offset * sizeof(Descriptor)).buffer;
			if (!info.buffer || info.offset % limits.minStorageBufferOffsetAlignment || info.range > limits.maxStorageBufferRange)
				return {};
			update.descriptorType = r.type;
			update.pTexelBufferView = nullptr;
			update.pBufferInfo = &info;
		}
		if ((r.type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || r.type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE) && !update.pImageInfo->imageView)
			return {};
	}
	return updates;
}

// info, the dispatch of XeFG's warp, with the rewritten one. A null set if it can't be
DispatchInfo CommandList::OwnWarp(VkPipeline kernel, const DispatchInfo& info, std::span<const VkWriteDescriptorSet> writes)
{
	const auto& pso = *pipeline;
	if (!pso.fastOwn)
		return { kernel, pso.layout, info.set, info.x, info.y, info.z };
	VkDescriptorBufferInfo buffers[2];
	const VkDescriptorSet set = device->AllocateSet(pso.mapSet);
	auto updates = set ? OwnWarpWrites(set, writes, true, buffers) : std::vector<VkWriteDescriptorSet>{};
	if (updates.empty())
		return {};
	const VkDescriptorImageInfo sampler{ pso.sampler };
	updates.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, WarpSampler, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLER, &sampler });
	device->vk.vkUpdateDescriptorSets(device->handle, uint32_t(updates.size()), updates.data(), 0, nullptr);
	return { kernel, pso.mapLayout, set, info.x, info.y, info.z };
}

// Whether this warp can go by the motion map, and if so the descriptors of its two dispatches, from the ones XeFG gave the warp, and
// what the composition will read
bool CommandList::PrepareMap(std::span<const VkWriteDescriptorSet> writes)
{
	auto& pso = *pipeline;
	const auto* w = rootWords.data();
	const auto value = [&](uint32_t i) { return std::bit_cast<float>(w[i]); };
	const uint32_t width = w[12] + 2, height = w[13] + 2;
	// color, in OpticalDispatch, has checked that the two frames' textures are of the output's size
	if (!pso.mapWarp || pso.mapFailed || !pso.edge || !TunedMap::KnownMap(w, pso.full))
	{
		static std::atomic_bool logged = false;
		if (pso.mapWarp && !logged.exchange(true))
			Log::Info("Rewritten warp: no motion map for motion vectors of {}x{} ({}x{} projected), {}x{} pixels of {} {}, jitter {} {}, "
				"time {}, images {}, frames at {} {} of {}x{} and {} {} of {}x{}", w[12], w[13], w[16], w[17], w[8], w[9], value(10), value(11),
				value(22), value(23), value(50), pso.mapFailed ? "failed" : "ready", w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
		return false;
	}

	if (!pso.maps[0] || pso.maps[0]->desc.Width < width || pso.maps[0]->desc.Height < height)
	{
		// New images leave VK_IMAGE_LAYOUT_UNDEFINED with the next command: from the next frame on
		pso.mapFailed = !CreateMaps(pso, width, height);
		return false;
	}

	const VkDescriptorSet set = device->AllocateSet(pso.mapSet);
	if (!set)
		return false;

	VkDescriptorBufferInfo buffers[2];
	auto updates = OwnWarpWrites(set, writes, false, buffers);
	if (updates.empty())
		return false;
	const VkDescriptorBufferInfo* splat = nullptr;
	for (const auto& update : updates)
		if (update.dstBinding == 8)
			splat = update.pBufferInfo;
		else if (update.dstBinding == 4)
			optical.motion = *update.pImageInfo;
		else if (update.dstBinding == 6)
			optical.noise = *update.pImageInfo;
	for (uint32_t i = 0; i < 2; ++i)
	{
		optical.maps[i] = { VK_NULL_HANDLE, pso.maps[i]->ImageView({ VK_IMAGE_VIEW_TYPE_2D, pso.maps[i]->format->vk, 0, 1, 0, 1 }),
			VK_IMAGE_LAYOUT_GENERAL };
		if (!optical.maps[i].imageView)
			return false;
		updates.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, WarpMaps + i, 0, 1,
			VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &optical.maps[i] });
		updates.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, WarpMapOutputs + i, 0, 1,
			VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &optical.maps[i] });
	}
	optical.sampler.sampler = pso.edge;
	updates.push_back({ VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, WarpSampler, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLER,
		&optical.sampler });
	device->vk.vkUpdateDescriptorSets(device->handle, uint32_t(updates.size()), updates.data(), 0, nullptr);

	// Whether the splat is by columns (TunedSplat.inl), and where the next ones can be
	auto& columns = device->columns;
	const auto* bound = RegisterBinding(pso, *rootSignature, D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 8);
	Resource* buffer = pso.rootDescriptors[bound->parameter] ? nullptr
		: DescriptorAt(tables[bound->parameter] + bound->offset * sizeof(Descriptor)).resource;
	if (columns.splatted && (buffer != columns.splatted || splat->offset != columns.offset || w[16] != columns.width ||
		w[17] != columns.height || splat->range < columns.Bytes(columns.width, columns.height)))
		return false;
	optical.columns = columns.splatted != nullptr;
	if (!optical.columns)
	{
		const bool aligned = !(splat->offset % device->properties.limits.minStorageBufferOffsetAlignment);
		columns.buffer = aligned && buffer && splat->range != VK_WHOLE_SIZE && splat->buffer == buffer->buffer ? buffer : nullptr;
		columns.offset = splat->offset, columns.range = splat->range;
	}

	optical.motionMap = optical.columns ? pso.columnMap : pso.motionMap;
	optical.mapWarp = w[48] == 1 ? pso.mapWarpHdr : pso.mapWarp;
	optical.mapLayout = pso.mapLayout;
	optical.mapSet = set;
	optical.mapX = (width + 15) / 16; // 16 x 16 cells per group for both variants
	optical.mapY = (height + 15) / 16;
	return true;
}
