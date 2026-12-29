// Included inside D3D12OnVk.cpp after CommandList. Optical warp in composition, for any GPU with what its kernels need (Device::opticalSupported).
#include "shaders/tuned/TunedCompositionQuadsSpv.h"
#include "shaders/tuned/TunedCleanFrameSpv.h"
#include "shaders/tuned/TunedHudBareSpv.h"
#include "shaders/tuned/TunedHudDrawnSpv.h"
#include "shaders/tuned/TunedHudSwaySpv.h"
#include "shaders/tuned/TunedHudGrowSpv.h"
#include "shaders/tuned/TunedHudLayerSpv.h"
#include "shaders/tuned/TunedHudMadeSpv.h"
#include "shaders/tuned/TunedHudNearSpv.h"
#include "shaders/tuned/TunedHudSpv.h"
#include "shaders/tuned/TunedHudTilesSpv.h"
#include "shaders/tuned/TunedOpticalSpv.h"
#include "shaders/tuned/TunedSharpQuadsSpv.h"

using TunedMap::Groups;
constexpr uint32_t OpticalWords = 40, MapWords = TunedMap::CompositionWords; // root constants of the composition, MapWords with the motion map
constexpr VkFormat OpticalFormat = VK_FORMAT_A2B10G10R10_UNORM_PACK32;
// Cleaner UI's lists of tiles (shaders/tuned/TunedHudLists.glsl): the compositions' and TunedHudLayer.comp's, how each starts and where its
// groups are in the buffer
enum HudList : uint32_t { PlainTiles, MaskTiles, LayerTiles, TrialTiles, HudLists };
constexpr uint32_t HudListStart[4] = { 64, 0, 1, 0 };
constexpr UINT HudListAt(HudList list) { return list * sizeof(HudListStart); }

const Binding* RegisterBinding(const PipelineState& pso, const RootSignature& rs,
	D3D12_DESCRIPTOR_RANGE_TYPE type, uint32_t reg)
{
	uint32_t param, offset;
	if (!rs.Locate(type, 0, reg, param, offset))
		return nullptr;
	for (const auto& b : pso.bindings)
		if (!b.sampler && b.count == 1 && b.parameter == param && b.offset == offset)
			return &b;
	return nullptr;
}

// Remove exactly four stores per optical UAV. Descriptor numbers are assigned by the
// translator, not the DXIL registers. Every other instruction (incl. the U-Net input)
// is copied verbatim. A translator change that breaks the pattern keeps the original.
bool OmitOpticalStores(std::span<const uint32_t> code, uint32_t a, uint32_t b, std::vector<uint32_t>& out)
{
	constexpr uint32_t Decorate = 71, BindingDecoration = 33, Load = 61, CopyObject = 83, ImageWrite = 99;
	if (a == b || code.size() < 5 || code[0] != 0x07230203u)
		return false;
	std::map<uint32_t, uint32_t> tags;
	uint32_t stores[2]{};
	out.assign(code.begin(), code.begin() + 5);
	for (size_t i = 5; i < code.size();)
	{
		const auto* w = code.data() + i;
		uint32_t n = w[0] >> 16, op = w[0] & 65535;
		if (!n || n > code.size() - i)
			return false;
		bool skip = false;
		if (op == Decorate && n == 4 && w[2] == BindingDecoration && (w[3] == a || w[3] == b))
			tags[w[1]] = w[3] == b;
		else if ((op == Load || op == CopyObject) && n >= 4 && tags.contains(w[3]))
			tags[w[2]] = tags.at(w[3]);
		else if (op == ImageWrite && n >= 4 && tags.contains(w[1]))
		{
			++stores[tags.at(w[1])];
			skip = true;
		}
		if (!skip)
			out.insert(out.end(), w, w + n);
		i += n;
	}
	return stores[0] == 4 && stores[1] == 4;
}

// A kernel for an image of any format in place of one of 10 bits: the same but for the format it declares
std::vector<uint32_t> AnyFormat(std::span<const uint32_t> code)
{
	constexpr uint32_t Capability = 17, WriteWithoutFormat = 56, TypeImage = 25, Rgb10A2 = 11;
	std::vector<uint32_t> out(code.begin(), code.begin() + 5);
	out.insert(out.end(), { 2u << 16 | Capability, WriteWithoutFormat });
	for (size_t i = 5; i < code.size() && code[i] >> 16; i += code[i] >> 16)
	{
		const auto* w = code.data() + i;
		if (w[0] == (2u << 16 | Capability) && w[1] == WriteWithoutFormat)
			continue;
		out.insert(out.end(), w, w + (w[0] >> 16));
		if ((w[0] & 65535) == TypeImage && w[8] == Rgb10A2)
			out[out.size() - (w[0] >> 16) + 8] = 0;
	}
	return out;
}

// Another pipeline for a PSO. constants: the kernel's specialization constants, from 0 on
// threads: of a subgroup, 0 as the driver chooses
bool CreateVariant(PipelineState& pso, VkPipelineLayout layout, std::span<const uint32_t> code, VkPipeline& pipeline,
	std::initializer_list<uint32_t> constants = {}, uint32_t threads = 0)
{
	auto& vk = pso.device->vk;
	const auto handle = pso.device->handle;
	VkShaderModuleCreateInfo moduleInfo{ VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
	moduleInfo.codeSize = code.size_bytes();
	moduleInfo.pCode = code.data();
	VkShaderModule module = VK_NULL_HANDLE;
	if (vk.vkCreateShaderModule(handle, &moduleInfo, nullptr, &module) != VK_SUCCESS)
		return false;
	VkComputePipelineCreateInfo ci{ VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
	ci.layout = layout;
	ci.stage = { VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
		VK_SHADER_STAGE_COMPUTE_BIT, module, "main" };
	std::vector<VkSpecializationMapEntry> entries;
	for (uint32_t i = 0; i < constants.size(); ++i)
		entries.push_back({ i, i * 4, 4 });
	const VkSpecializationInfo specialization{ uint32_t(entries.size()), entries.data(), entries.size() * 4, constants.begin() };
	if (!entries.empty())
		ci.stage.pSpecializationInfo = &specialization;
	const VkPipelineShaderStageRequiredSubgroupSizeCreateInfo subgroup{
		VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, threads };
	if (threads)
		ci.stage.pNext = &subgroup;
	auto result = vk.vkCreateComputePipelines(handle, pso.device->pipelineCache, 1, &ci, nullptr, &pipeline);
	if (result != VK_SUCCESS && threads)
	{
		Log::Warn("Compositions: one can't be made in subgroups of {}, as the driver chooses instead", threads);
		ci.stage.pNext = nullptr;
		result = vk.vkCreateComputePipelines(handle, pso.device->pipelineCache, 1, &ci, nullptr, &pipeline);
	}
	vk.vkDestroyShaderModule(handle, module, nullptr);
	return result == VK_SUCCESS;
}

// An image of the dll's own for a kernel to write and others to read, null if it can't be. It leaves VK_IMAGE_LAYOUT_UNDEFINED with the
// next command: usable from the next evaluation on
Resource* CreateStorageImage(Device* device, uint32_t width, uint32_t height, DXGI_FORMAT format)
{
	D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, width, height, 1, 1, format, { 1, 0 },
		D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };
	VkMemoryRequirements reqs;
	auto image = CreateResource(device, desc, reqs);
	if (!image)
		return nullptr;
	image->memory = device->Allocate(reqs.size, D3D12_HEAP_TYPE_DEFAULT, reqs.memoryTypeBits, &image->mapped);
	if (image->memory && BindMemory(image, image->memory, 0))
		return image;
	Object::Release(image);
	return nullptr;
}

// And a buffer. type: D3D12_HEAP_TYPE_READBACK for one that the CPU reads, mapped
Resource* CreateStorageBuffer(Device* device, uint64_t size, D3D12_HEAP_TYPE type = D3D12_HEAP_TYPE_DEFAULT)
{
	D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, size, 1, 1, 1, DXGI_FORMAT_UNKNOWN, { 1, 0 },
		D3D12_TEXTURE_LAYOUT_ROW_MAJOR, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };
	VkMemoryRequirements reqs;
	auto buffer = CreateResource(device, desc, reqs);
	if (!buffer)
		return nullptr;
	buffer->memory = device->Allocate(reqs.size, type, reqs.memoryTypeBits, &buffer->mapped);
	if (buffer->memory && BindMemory(buffer, buffer->memory, 0) && (type == D3D12_HEAP_TYPE_DEFAULT || buffer->mapped))
		return buffer;
	Object::Release(buffer);
	return nullptr;
}

bool CreateOpticalPipeline(PipelineState& pso, const RootSignature& rs, std::span<const uint32_t> original)
{
	auto device = pso.device;
	auto& vk = device->vk;
	const auto handle = device->handle;
	std::vector<uint32_t> warp;
	std::span<const uint32_t> code;
	VkPipelineLayout layout = pso.layout;
	if (!pso.finalComposition)
	{
		const auto a = RegisterBinding(pso, rs, D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1);
		const auto b = RegisterBinding(pso, rs, D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2);
		if (rs.rootWords != 51 || !a || !b || a->type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
			b->type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE || !OmitOpticalStores(original, a->binding, b->binding, warp))
			return false;
		code = warp;
	}
	else
	{
		if (rs.rootWords != 18)
			return false;
		std::vector<VkDescriptorSetLayoutBinding> entries;
		for (uint32_t slot : { 0u, 2u, 3u, 4u, 8u, 9u, 10u, 11u, 12u, 13u, 15u, 20u, 21u }) // 2, 13, 15: Cleaner UI's
			entries.push_back({ slot, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT });
		for (uint32_t slot : { 5u, 6u, 7u, 17u, 18u })
			entries.push_back({ slot, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT });
		for (uint32_t slot : { 14u, 16u, 33u }) // 33: Cleaner UI's
			entries.push_back({ slot, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT });
		entries.push_back({ 19, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT });
		for (uint32_t slot : { 27u, 28u, 29u, 31u }) // the motion map, the game's motion vectors and the threshold texture
			entries.push_back({ slot, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT });
		entries.push_back({ 32, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT }); // Cleaner UI's lists
		VkDescriptorSetLayoutCreateInfo setInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
		setInfo.bindingCount = uint32_t(entries.size());
		setInfo.pBindings = entries.data();
		VkDescriptorSetLayout newSet = VK_NULL_HANDLE;
		if (vk.vkCreateDescriptorSetLayout(handle, &setInfo, nullptr, &newSet) != VK_SUCCESS)
			return false;
		pso.opticalSet = newSet;
		VkPushConstantRange pc{ VK_SHADER_STAGE_COMPUTE_BIT, 0, MapWords * 4 };
		VkPipelineLayoutCreateInfo info{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
		info.setLayoutCount = info.pushConstantRangeCount = 1;
		info.pSetLayouts = &pso.opticalSet;
		info.pPushConstantRanges = &pc;
		if (vk.vkCreatePipelineLayout(handle, &info, nullptr, &layout) != VK_SUCCESS)
			return false;
		pso.opticalLayout = layout;
		// The ones that write the output, which only here is of 10 bits for sure
		const auto create = [&](std::span<const uint32_t> kernel, VkPipeline& pipeline, std::initializer_list<uint32_t> constants = {},
			uint32_t threads = 0)
		{
			return pso.packed ? device->fastWarpSupported && CreateVariant(pso, layout, AnyFormat(kernel), pipeline, constants, threads)
				: CreateVariant(pso, layout, kernel, pipeline, constants, threads);
		};
		// Sharper motion's and Cleaner UI's
		const auto createSharp = [&](std::span<const uint32_t> kernel, VkPipeline& pipeline, std::initializer_list<uint32_t> constants = {})
		{
			return create(kernel, pipeline, constants, device->compositionThreads);
		};
		if (device->fastWarpSupported && !create(MapComposition, pso.mapComposition))
			Log::Warn("Rewritten warp: no composition with the motion map");
		if (pso.mapComposition && !create(QuadComposition, pso.quadComposition))
			Log::Warn("Rewritten warp: no composition by quads");
		if (pso.quadComposition && (!createSharp(SharpComposition, pso.sharpComposition) || !createSharp(SharpColumns, pso.sharpColumns) ||
			!createSharp(SharpFull, pso.sharpFull[0], { 0 }) || !createSharp(SharpFull, pso.sharpFull[1], { 1 })))
			Log::Warn("Sharper motion: no composition by quads");
		if (pso.sharpFull[1] && (!createSharp(SharpHudless, pso.sharpHudless[0]) || !createSharp(SharpColumnsHudless, pso.sharpHudless[1]) ||
			!createSharp(SharpFullHudless, pso.sharpFullHudless[0], { 0 }) || !createSharp(SharpFullHudless, pso.sharpFullHudless[1], { 1 })))
			Log::Warn("Sharper motion: no composition by quads with the game's interface added");
		if (pso.quadComposition && (!createSharp(QuadCompositionMade, pso.quadMade) || !create(QuadCompositionList, pso.quadList) ||
			!createSharp(SharpCompositionList, pso.sharpList) || !createSharp(SharpColumnsList, pso.sharpColumnsList) ||
			!createSharp(SharpFullList, pso.sharpFullList[0], { 0 }) || !createSharp(SharpFullList, pso.sharpFullList[1], { 1 }) ||
			!CreateVariant(pso, layout, HudTilesBare, pso.hudTilesBare) || !CreateVariant(pso, layout, HudGrow, pso.hudGrow) ||
			!CreateVariant(pso, layout, HudNear, pso.hudNear) || !CreateVariant(pso, layout, HudLayer, pso.hudLayer) ||
			!CreateVariant(pso, layout, HudMadeRaw, pso.hudRaw) || !CreateVariant(pso, layout, HudMade, pso.hudMade[0]) ||
			!CreateVariant(pso, layout, HudMadeOlder, pso.hudMade[1]) || !CreateVariant(pso, layout, HudBareMade, pso.hudBareMade) ||
			!(device->wideSubgroups ? CreateVariant(pso, layout, HudMask, pso.hudMask)
				: CreateVariant(pso, layout, HudMaskSmall, pso.hudMask))))
			Log::Warn("Cleaner UI: not available");
		if (pso.hudMask && (!createSharp(QuadCompositionBare, pso.quadBare) || !createSharp(QuadCompositionSway, pso.quadSway) ||
			!CreateVariant(pso, layout, SwayCoarse, pso.swayCoarse) || !CreateVariant(pso, layout, SwayFine, pso.swayFine) ||
			!CreateVariant(pso, layout, SwaySpread, pso.swaySpread) || !CreateVariant(pso, layout, HudBare, pso.hudBare)))
			Log::Warn("Cleaner UI: not by the game's HUDless image");
		if (pso.hudBare && (!CreateVariant(pso, layout, HudDrawn, pso.hudDrawn) || !create(CleanFrame, pso.cleanFrame)))
			Log::Warn("Cleaner UI: XeFG gets the real frames with interface");
		// Vulkan makes a pipeline with the size asked for, or fails. The size that a driver chooses for one, it doesn't tell without an extension
		if (pso.sharpComposition)
			Log::Info("Compositions: Sharper motion's and Cleaner UI's in {}", device->compositionThreads
				? std::format("subgroups of {}", device->compositionThreads) : "the subgroups that the driver chooses");
		return pso.packed ? create(OpticalComposition8, pso.optical) : create(OpticalComposition, pso.optical);
	}
	return CreateVariant(pso, layout, code, pso.optical);
}

void CommandList::Emit(const DispatchInfo& info, const uint32_t* words, uint32_t count,
	const std::vector<TunedWaits::Memory>* used)
{
	auto& vk = device->vk;
	const auto& [handle, layout, set, x, y, z, indirect] = info;
	vk.vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, handle);
	if (set)
		vk.vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &set, 0, nullptr);
	if (count)
		vk.vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, count * 4, words);

	if (indirect)
		vk.vkCmdDispatchIndirect(cmd, indirect, x);
	else
		vk.vkCmdDispatch(cmd, x, y, z);
	device->unflushed |= VK_ACCESS_SHADER_WRITE_BIT;
	if (used)
		device->waits.Add(*used);
	else
		device->waits.Unknown();
}

// A copy, timestamp, layout transition, unknown dispatch or incomplete network takes
// this path with useOptical=false. No shader has skipped a write until both ends match.
// map: the warp goes by the motion map, a dispatch before it (TunedWarp.inl), and leaves no image to the composition.
// hud, only with map: the mask only needs what the warp does and runs next to the map's. Each of the others needs the one before, and
// runs next to the warp and to the first passes of the network. The lists that they write are for indirect dispatches.
void CommandList::FlushOptical(bool useOptical, bool map, const HudPasses* hud)
{
	if (steps.empty())
		return;
	Settle(device, cmd); // the warp reads what the passes before it wrote
	if (map)
		device->columns.mapped = true;
	if (map && optical.columns)
		device->columns.undone = 0;
	else
		UndoColumns(); // any warp but the one with the map reads XeFG's splat
	auto& warp = steps.front();
	if (map)
	{
		// The composition of the frame before may still be reading the map
		if (device->unflushed)
			Barrier(device, cmd);
		if (hud)
		{
			uint32_t start[HudLists][std::size(HudListStart)];
			for (auto& list : start)
				std::ranges::copy(HudListStart, list);
			device->vk.vkCmdUpdateBuffer(cmd, hud->lists, 0, sizeof(start), start);
			device->unflushed |= VK_ACCESS_TRANSFER_WRITE_BIT;
		}
		Emit({ optical.motionMap, optical.mapLayout, optical.mapSet, optical.mapX, optical.mapY, 1 }, warp.words, warp.count);
		if (hud)
			for (const DispatchInfo* pass : { &hud->mask, &hud->raw[0], &hud->raw[1], &hud->bare })
				if (pass->set)
					Emit(*pass, pass == &hud->bare ? hud->bareWords : hud->words, MapWords);
		Barrier(device, cmd, {}, hud);
		if (hud && hud->bare.set)
		{
			// Nothing on the GPU reads or writes either after it, until the next pair's
			device->vk.vkCmdCopyBuffer(cmd, hud->watched, hud->counts, uint32_t(std::size(hud->counted)), hud->counted);
			device->unflushed |= VK_ACCESS_TRANSFER_WRITE_BIT;
		}
		warp.info.pipeline = optical.mapWarp;
		warp.info.layout = optical.mapLayout;
		warp.info.set = optical.mapSet;
		uint32_t numbers[TunedMap::WarpWords];
		TunedMap::WarpNumbers(warp.words, numbers);
		std::copy_n(numbers, TunedMap::WarpWords, warp.words);
		warp.count = TunedMap::WarpWords;
	}
	else if (useOptical)
		warp.info = optical.warp;
	Plugin::options.fastWarpActive = map ? 2 : optical.fast ? 1 : 0;
	const DispatchInfo* next[11]{};
	uint32_t waiting = 0;
	if (map && hud)
		for (const DispatchInfo* pass : { &hud->grow, &hud->trials, &hud->layer, &hud->made[0], &hud->made[1], &hud->found, &hud->coarse,
			&hud->fine, &hud->spread, &hud->drawn, &hud->tiles })
			if (pass->set)
				next[waiting++] = pass;
	uint32_t done = 0;
	for (const Step& s : steps)
	{
		if (s.cuda)
		{
			uint64_t arguments[std::size(s.words) / 2];
			memcpy(arguments, s.words, s.count * 4);
			FullBarrier(device, cmd);
			if (done < waiting) // next to it
				Emit(*next[done++], hud->words, MapWords);
			Launch(device, cmd, *s.cuda, s.info.x, s.info.y, { arguments, s.count / 2 });
			FullBarrier(device, cmd);
			continue;
		}
		// The kernels of a layer with fewer products, one for every 16 channels of its output, run next to each other
		const bool together = s.own && !s.waited && &s != &steps.back();
		const bool more = !together && done < waiting;
		if (more)
			Emit(*next[done++], hud->words, MapWords);
		Emit(s.info, s.words, s.count);
		if (!together)
			Barrier(device, cmd, {}, more);
	}
	while (done < waiting)
	{
		Emit(*next[done++], hud->words, MapWords);
		Barrier(device, cmd, {}, true);
	}
	steps.clear();
	optical = {};
	device->opticalOwner = nullptr;
}

// Cleaner UI: whether the composition can go by the real frames without interface, the game's or the ones made here, and if so the images of
// its passes for this pair of real frames, which may still have to be written, and the ones of the pair before
bool CommandList::PrepareHud(HudImages& images)
{
	auto& pso = *pipeline;
	if (!pso.hudMask || pso.hudFailed) // the last of its kernels to be created
		return false;
	const uint32_t width = optical.width, height = optical.height, tilesX = Groups(width, 16), tilesY = Groups(height, 16);
	const auto keep = [&](Resource*& resource, Resource* created)
	{
		// Another output size: the GPU may still be using the one before
		if (auto* old = std::exchange(resource, created))
		{
			std::scoped_lock lock(device->mutex);
			device->held[device->poolSlot].push_back(old);
		}
		pso.hudFailed |= !created;
	};
	// A texel for every pixels x pixels of the output
	const auto create = [&](Resource*& image, uint32_t pixels, DXGI_FORMAT format)
	{
		keep(image, pso.hudFailed ? nullptr : CreateStorageImage(device, Groups(width, pixels), Groups(height, pixels), format));
	};
	const auto ready = [&]
	{
		if (!pso.hudFailed)
			return false; // with the next evaluation
		Log::Warn("Cleaner UI: no memory for its images");
		// Nor for the ones that there was
		for (auto* image : { &pso.hudMasks[0], &pso.hudMasks[1], &pso.hudWides[0], &pso.hudWides[1], &pso.hudWays[0], &pso.hudWays[1],
			&pso.hudLayers[0], &pso.hudLayers[1], &pso.hudScenes, &pso.hudTileMap, &pso.hudLists, &pso.hudBareTiles[0], &pso.hudBareTiles[1], &pso.hudCounts,
			&pso.hudSmalls[0], &pso.hudSmalls[1], &pso.hudSways[0], &pso.hudSways[1], &pso.hudMades[0], &pso.hudMades[1], &pso.hudMadeTiles[0],
			&pso.hudMadeTiles[1], &pso.hudMadeSmalls[0], &pso.hudMadeSmalls[1], &pso.hudMadeLists })
			keep(*image, nullptr);
		return false;
	};
	const auto view = [](Resource* image, VkFormat format = VK_FORMAT_UNDEFINED) -> VkDescriptorImageInfo
	{
		return { VK_NULL_HANDLE, image->ImageView({ VK_IMAGE_VIEW_TYPE_2D, format ? format : image->format->vk, 0, 1, 0, 1 }),
			VK_IMAGE_LAYOUT_GENERAL };
	};

	// shaders/tuned/TunedHudLists.glsl: how each list starts, a uint per tile for each and for the pairs' stamps, two rows more, and what
	// TunedHudBare.comp counts
	const VkDeviceSize counted = HudLists * sizeof(HudListStart) + (VkDeviceSize(tilesX) * tilesY * (HudLists + 1) + tilesX * 2) * 4;
	const VkDeviceSize bytes = counted + TunedMap::BareWatch::Bytes(tilesX, tilesY);
	if (!pso.hudCounts || pso.hudBareTiles[0]->desc.Width != tilesX || pso.hudBareTiles[0]->desc.Height != tilesY)
	{
		for (auto*& image : pso.hudBareTiles)
			create(image, 16, DXGI_FORMAT_R8G8_UNORM);
		for (auto*& image : pso.hudSmalls)
			create(image, 4, DXGI_FORMAT_R8_UNORM);
		for (auto*& image : pso.hudSways)
			create(image, 16, DXGI_FORMAT_R16G16B16A16_FLOAT);
		keep(pso.hudLists, pso.hudFailed ? nullptr : CreateStorageBuffer(device, bytes));
		keep(pso.hudCounts, pso.hudFailed ? nullptr : CreateStorageBuffer(device, (TunedMap::BareWatch::Counts + TunedMap::CleanWatch::Counts) * 4, D3D12_HEAP_TYPE_READBACK));
		pso.hudPair = pso.barePair = 0; // nothing in them yet
		pso.bareWatch = {};
		return ready();
	}
	images.bareLists = { pso.hudLists->buffer, 0, VK_WHOLE_SIZE };
	images.counts = pso.hudCounts->buffer;
	images.counted[0] = { counted, 0, TunedMap::BareWatch::Counts * 4 };
	images.counted[1] = { bytes - TunedMap::CleanWatch::Counts * 4, TunedMap::BareWatch::Counts * 4, TunedMap::CleanWatch::Counts * 4 };
	for (uint32_t i = 0; i < 2; ++i)
		if (images.sways[i] = view(pso.hudSways[i]); !images.sways[i].imageView)
			return false;
	const auto whole = [&](const Resource* image) { return image && image->image && image->desc.Width == width && image->desc.Height == height; };
	const bool only = Plugin::hudlessNvngx; // by the game's image or not at all
	if (pso.hudBare && whole(device->uiBare[0]) && whole(device->uiBare[1]))
	{
		const auto* counts = reinterpret_cast<const volatile uint32_t*>(pso.hudCounts->mapped);
		if (pso.bareWatch.Pair(counts, tilesX * tilesY, Plugin::hudlessColors == Plugin::HudlessColors::Matched, only, device->uiPair))
			Plugin::CleanUiImage(pso.bareWatch);
		Plugin::CleanUiPairs(pso.bareWatch);
		images.byBare = pso.bareWatch.use || (only && pso.bareWatch.look) || device->uiShown[0]; // what XeFG makes of the ones without needs it back
		if (images.byBare || pso.bareWatch.look)
		{
			const uint32_t current = pso.barePair == device->uiPair ? pso.bareCurrent : pso.bareCurrent ^ 1;
			for (uint32_t i = 0; i < 2; ++i)
			{
				images.game.bare[i] = view(device->uiBare[i]);
				images.game.tiles[i] = view(pso.hudBareTiles[current ^ i]);
				images.game.smalls[i] = view(pso.hudSmalls[current ^ i]);
				if (!images.game.bare[i].imageView || !images.game.tiles[i].imageView || !images.game.smalls[i].imageView)
					return false;
			}
		}
		for (uint32_t i = 0; i < 2 && device->uiShown[0]; ++i)
			if (images.shown[i] = view(device->uiShown[i]); !images.shown[i].imageView)
				return false;
		if (images.byBare)
		{
			if (images.given = view(device->uiShown[0] ? device->uiGame : device->uiBare[1]); !images.given.imageView)
				return false;
			images.lists = images.bareLists;
			static std::atomic_bool logged = false;
			if (!logged.exchange(true))
				Log::Info("Cleaner UI: active, in the composition, by the game's HUDless image");
			return true;
		}
	}
	if (only)
		return false;

	if (!pso.hudLayers[0] || pso.hudLayers[0]->desc.Width != width || pso.hudLayers[0]->desc.Height != height)
	{
		for (uint32_t i = 0; i < 2; ++i)
		{
			create(pso.hudMasks[i], 2, DXGI_FORMAT_R8G8_UNORM);
			create(pso.hudWides[i], 4, DXGI_FORMAT_R8G8_UNORM);
			create(pso.hudWays[i], 16, DXGI_FORMAT_R8G8_UNORM);
			create(pso.hudLayers[i], 1, DXGI_FORMAT_R16G16B16A16_FLOAT); // 28 MB at 1440p, 63 at 4K
			create(pso.hudMades[i], 1, DXGI_FORMAT_R10G10B10A2_UNORM); // and half of that
			create(pso.hudMadeTiles[i], 16, DXGI_FORMAT_R8G8_UNORM);
			create(pso.hudMadeSmalls[i], 4, DXGI_FORMAT_R8_UNORM);
		}
		create(pso.hudScenes, 1, DXGI_FORMAT_R32_UINT);
		create(pso.hudTileMap, 16, DXGI_FORMAT_R8_UNORM); // a group of the compositions
		keep(pso.hudMadeLists, pso.hudFailed ? nullptr : CreateStorageBuffer(device, bytes));
		pso.hudPair = 0; // nothing in them yet
		return ready();
	}
	const uint32_t current = pso.hudPair == device->uiPair ? pso.hudCurrent : pso.hudCurrent ^ 1;
	for (uint32_t i = 0; i < 2; ++i)
	{
		images.masks[i] = view(pso.hudMasks[current ^ i]);
		images.wides[i] = view(pso.hudWides[current ^ i]);
		images.layers[i] = view(pso.hudLayers[current ^ i]);
		images.ways[i] = view(pso.hudWays[current ^ i]);
		images.made.bare[i] = view(pso.hudMades[current ^ 1 ^ i]);
		images.written[i] = view(pso.hudMades[current ^ 1 ^ i], VK_FORMAT_R32_UINT);
		images.made.tiles[i] = view(pso.hudMadeTiles[current ^ i]);
		images.made.smalls[i] = view(pso.hudMadeSmalls[current ^ i]);
		for (const auto* image : { &images.masks[i], &images.wides[i], &images.layers[i], &images.ways[i], &images.made.bare[i],
			&images.written[i], &images.made.tiles[i], &images.made.smalls[i] })
			if (!image->imageView)
				return false;
	}
	images.lists = { pso.hudMadeLists->buffer, 0, VK_WHOLE_SIZE };
	images.tiles = view(pso.hudTileMap);
	images.scenes = view(pso.hudScenes);
	if (!images.tiles.imageView || !images.scenes.imageView)
		return false;
	static std::atomic_bool logged = false;
	if (!logged.exchange(true))
		Log::Info("Cleaner UI: active, in the composition");
	return true;
}

// What else the passes that put the interface back go with
uint32_t CleanWith()
{
	const auto& o = Plugin::options;
	return (o.opticalCompose ? 1 : 0) | (o.fastWarp ? 2 : 0) | (o.sharpBlend ? 4 : 0) | (o.columnSplat ? 8 : 0) | (o.profile ? 16 : 0);
}

// NetworkPort::CleanFrameWanted
bool WantsClean(Device& device, uint64_t pair, uint32_t width, uint32_t height)
{
	const auto& ran = device.uiRan;
	if (!pair || !ran.pso || !(ran.pair == pair || TunedMap::Remembered(ran.pair, pair)) || !ran.pso->cleanFrame || !ran.pso->hudDrawn)
		return false;
	auto& pso = *ran.pso;
	return !pso.hudFailed && pso.hudCounts && pso.bareWatch.known && pso.bareWatch.use && pso.hudBareTiles[0]->desc.Width == Groups(width, 16) &&
		pso.hudBareTiles[0]->desc.Height == Groups(height, 16) &&
		pso.cleanWatch.Goes(reinterpret_cast<const volatile uint32_t*>(pso.hudCounts->mapped) + TunedMap::BareWatch::Counts, pair,
			Groups(width, 16) * Groups(height, 16));
}

// XeFG got those and something else than the composition that puts the interface back ran, so this generated frame has none
void CleanMissed(Device& device)
{
	if (auto* pso = device.uiRan.pso)
		pso->cleanWatch.Stop(device.uiPair);
	static uint32_t times = 0;
	if (std::has_single_bit(++times))
		Log::Warn("Cleaner UI: a generated frame was left without interface, {} so far. XeFG gets the shown frames for a while", times);
}

// NetworkPort::CleanFrames, before XeFG records anything: the newer frame, by what the pairs before found that the game draws in both images
void CommandList::CleanFrame(NetworkPort::CleanFrames& frames)
{
	device->uiDone = false;
	frames.goes = false;
	auto& ran = device->uiRan;
	if (!frames.clean[1] || !frames.shown[1])
		return;
	const auto& desc = As<Resource>(frames.shown[1])->desc;
	const uint32_t width = uint32_t(desc.Width), height = desc.Height;
	const bool wanted = WantsClean(*device, device->uiPair, width, height), same = ran.with == CleanWith(), before = ran.pair == device->uiPair;
	ran.pair = 0; // until this one's composition
	if (!wanted || !(frames.first || before))
		return;
	auto& pso = *ran.pso;
	if (frames.first)
	{
		const auto view = [](Resource* image) -> VkDescriptorImageInfo
			{ return { VK_NULL_HANDLE, image->ImageView({ VK_IMAGE_VIEW_TYPE_2D, image->format->vk, 0, 1, 0, 1 }), VK_IMAGE_LAYOUT_GENERAL }; };
		const std::pair<uint32_t, VkDescriptorImageInfo> images[] = { { 4, view(device->uiBare[1]) }, { 14, view(As<Resource>(frames.clean[1])) },
			{ 20, view(As<Resource>(frames.shown[0])) }, { 21, view(As<Resource>(frames.shown[1])) } };
		const VkDescriptorBufferInfo lists{ pso.hudLists->buffer, 0, VK_WHOLE_SIZE };
		const auto set = device->AllocateSet(pso.opticalSet);
		if (!set || std::ranges::any_of(images, [](const auto& i) { return !i.second.imageView; }))
			return;
		VkWriteDescriptorSet updates[5]{};
		uint32_t n = 0;
		for (const auto& [slot, image] : images)
			updates[n++] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, slot, 0, 1,
				slot == 14 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &image };
		updates[n++] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 32, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &lists };
		device->vk.vkUpdateDescriptorSets(device->handle, n, updates, 0, nullptr);
		uint32_t words[MapWords]{};
		words[0] = ++pso.cleanTurn, words[1] = 3, words[12] = width, words[13] = height;
		Record();
		Barrier(device, cmd);
		Emit({ pso.cleanFrame, pso.opticalLayout, set, Groups(Groups(width, 16), 8), Groups(Groups(height, 16), 8), 1 }, words, MapWords);
		Barrier(device, cmd);
		words[1] = 2;
		Emit({ pso.cleanFrame, pso.opticalLayout, set, Groups(width, 8), Groups(height, 8), 1 }, words, MapWords);
		Barrier(device, cmd);
		frames.written = true;
	}
	if (!same || !frames.clean[0] || !(frames.first || pso.cleanPair == device->uiPair))
		return;
	static std::atomic_bool logged = false;
	if (!logged.exchange(true))
		Log::Info("Cleaner UI: XeFG gets the real frames without interface");
	pso.cleanPair = device->uiPair;
	frames.goes = true;
	device->uiGame = device->uiBare[1];
	for (uint32_t i = 0; i < 2; ++i)
		device->uiShown[i] = As<Resource>(frames.shown[i]), device->uiBare[i] = As<Resource>(frames.clean[i]);
}

bool OverlapsResource(const Resource* a, const Resource* b)
{
	if (!a || !b)
		return false;
	if (a == b || (a->image && a->image == b->image) || (a->buffer && a->buffer == b->buffer))
		return true;
	return a->heap && a->heap == b->heap && a->heapOffset < b->heapOffset + b->heapSize &&
		b->heapOffset < a->heapOffset + a->heapSize;
}

bool CommandList::OpticalDispatch(const DispatchInfo& info, std::span<const VkWriteDescriptorSet> writes, bool redirected)
{
	if (!info.set || !rootSignature || allocator || route.written || !Plugin::options.opticalCompose ||
		Plugin::options.profile || capturing || pipeline->rootWords > 51 ||
		rootWords.size() != pipeline->rootWords)
		return false;

	const auto descriptor = [&](const Binding* b) -> const Descriptor*
	{
		if (!b || b->count != 1 || b->parameter >= tables.size() || b->parameter >= pipeline->rootDescriptors.size() ||
			pipeline->rootDescriptors[b->parameter] || !tables[b->parameter])
			return nullptr;
		return &DescriptorAt(tables[b->parameter] + b->offset * sizeof(Descriptor));
	};
	constexpr auto srv = D3D12_DESCRIPTOR_RANGE_TYPE_SRV, uav = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
	const auto binding = [&](D3D12_DESCRIPTOR_RANGE_TYPE type, uint32_t i)
		{ return RegisterBinding(*pipeline, *rootSignature, type, i); };
	const auto image = [&](D3D12_DESCRIPTOR_RANGE_TYPE type, uint32_t i) -> const VkDescriptorImageInfo*
	{
		const auto* b = binding(type, i);
		if (!b || b->viewType != VK_IMAGE_VIEW_TYPE_2D ||
			b->type != (type == srv ? VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE))
			return nullptr;
		for (const auto& w : writes)
			if (w.dstBinding == b->binding && w.pImageInfo && w.pImageInfo->imageView)
				return w.pImageInfo;
		return nullptr;
	};
	const auto color = [&](D3D12_DESCRIPTOR_RANGE_TYPE type, uint32_t i) -> Resource*
	{
		const auto* d = descriptor(binding(type, i));
		if (!d || !d->resource || d->kind != Descriptor::Image || !(optical.packed ? d->key.format == VK_FORMAT_R8G8B8A8_UNORM ||
			d->key.format == VK_FORMAT_B8G8R8A8_UNORM : d->key.format == OpticalFormat) ||
			d->key.baseMip || d->key.baseLayer || d->resource->desc.Width != optical.width ||
			d->resource->desc.Height != optical.height || !image(type, i))
			return nullptr;
		const auto& c = d->key.components;
		if (type == srv && (c.r != VK_COMPONENT_SWIZZLE_R || c.g != VK_COMPONENT_SWIZZLE_G ||
			c.b != VK_COMPONENT_SWIZZLE_B))
			return nullptr;
		return d->resource;
	};
	const auto buffer = [&](uint32_t i, VkDeviceSize bytes) -> const Descriptor*
	{
		const auto* d = descriptor(binding(srv, i));
		if (!d || !d->resource || !d->buffer.buffer || d->buffer.range < bytes ||
			d->buffer.range > device->properties.limits.maxStorageBufferRange ||
			d->buffer.offset % device->properties.limits.minStorageBufferOffsetAlignment)
			return nullptr;
		return d;
	};
	const auto save = [&]
	{
		Step& s = steps.emplace_back();
		s.info = info;
		s.count = pipeline->rootWords;
		s.own = pipeline->own;
		std::copy_n(rootWords.data(), s.count, s.words);
		if (pipeline->warp && pipeline->full) // XeFG's doesn't use it either: a cell is a pixel
			s.words[22] = s.words[23] = 0;
		device->opticalOwner = this;
		return true;
	};
	const auto overlaps = [&](const Resource* r)
	{
		for (uint32_t i = 0; i < std::size(optical.sources); ++i)
		{
			if (!optical.sources[i] || !OverlapsResource(r, optical.sources[i]))
				continue;
			if (i < 3)
				return true;
			if (i == 5) // only the sharper composition reads the projected motion vectors that late
			{
				optical.splat = {};
				continue;
			}
			// Only the composition with the motion map reads it that late: without the map the warp stores what it needs
			static std::atomic_bool logged = false;
			if (optical.mapSet && !logged.exchange(true))
				Log::Info("Rewritten warp: no motion map, its input {} is overwritten before the composition", i);
			optical.mapSet = VK_NULL_HANDLE;
		}
		return false;
	};

	if (steps.empty())
	{
		if (!pipeline->warp || !pipeline->HasOptical() || redirected || info.z != 1 || rootWords.size() != 51)
			return false;
		const auto* w = rootWords.data();
		const uint32_t width = w[38], height = w[39];
		if (!TunedMap::KnownWarp(w, info.x, info.y))
			return false;
		const auto* flow = buffer(0, (uint64_t(w[37] - 1) * w[46] + w[36]) * 8);
		const auto* input = descriptor(binding(uav, 0));
		if (!flow || !input || !input->resource || input->kind != Descriptor::Image)
			return false;
		optical = {};
		optical.width = width, optical.height = height;
		optical.packed = pipeline->packed, optical.full = pipeline->full;
		std::copy_n(reinterpret_cast<const float*>(w + 22), 2, optical.jitter);
		optical.sources[0] = flow->resource;
		optical.flow = flow->buffer;
		for (const auto& b : pipeline->bindings)
			if (b.sampler)
				optical.sampler.sampler = b.sampler;
		if (!optical.sampler.sampler)
			return false;
		for (uint32_t i = 0; i < 2; ++i)
		{
			optical.sources[1 + i] = color(srv, 2 + i);
			if (!optical.sources[1 + i])
				return false;
			optical.colors[i] = *image(srv, 2 + i);
		}
		if (overlaps(input->resource))
			return false;
		for (uint32_t i = 0; i < (optical.packed ? 3u : 4u); ++i)
		{
			auto* r = color(uav, 1 + i);
			if (!r || overlaps(r) || r->external)
				return false;
			optical.warps[i] = r;
		}
		optical.fast = Plugin::options.fastWarp && pipeline->fastOptical;
		optical.warp = { pipeline->optical, pipeline->layout, info.set, info.x, info.y, info.z };
		if (optical.fast || !pipeline->optical)
			optical.warp = OwnWarp(pipeline->fastOptical, info, writes);
		if (!optical.warp.set)
			return false;
		if (const auto *motion = descriptor(binding(srv, 4)), *noise = descriptor(binding(srv, 6));
			Plugin::options.fastWarp && motion && motion->resource && noise && noise->resource && PrepareMap(writes))
		{
			optical.sources[3] = motion->resource;
			optical.sources[4] = noise->resource;
			if (const auto* splat = buffer(8, uint64_t(w[16] + (optical.columns ? 1 : 0)) * w[17] * 8))
			{
				optical.sources[5] = splat->resource;
				optical.splat = splat->buffer;
			}
		}
		return save();
	}

	if (steps.size() > 32 || (redirected && !pipeline->finalComposition))
		return false;
	// XeFG's own layers of the network, on a GPU without wave matrices or dot products for the port's, or while its kernels
	// are being created. All they write is XeFG's: buffers and images that may share memory with what waits
	if (!pipeline->own && !pipeline->finalComposition && !optical.unet)
	{
		for (const auto& b : pipeline->bindings)
		{
			if (b.sampler)
				continue;
			for (uint32_t i = 0; i < b.count; ++i)
			{
				uint64_t offset = 0;
				const uint64_t at = b.parameter < tables.size() ? tables[b.parameter] : 0;
				const bool address = b.parameter < pipeline->rootDescriptors.size() && pipeline->rootDescriptors[b.parameter];
				Resource* r = !at ? nullptr : address ? device->FindAddress(at, offset)
					: DescriptorAt(at + (b.offset + i) * sizeof(Descriptor)).resource;
				if (!r || std::ranges::any_of(optical.warps, [&](const Resource* warp) { return OverlapsResource(r, warp); }) ||
					(b.write && overlaps(r)))
					return false;
				if (b.type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
					optical.tensor = r; // of the last one, the network's output
			}
		}
		return save();
	}
	// The port's other UAVs are committed tensor buffers. The final U-Net image may be
	// placed on a shared XeFG heap. Never extend the flow lifetime past an aliasing write.
	if (pipeline->own && !optical.unet)
		return false;
	if (pipeline->own && !optical.tensor)
	{
		for (const auto& b : pipeline->bindings)
		{
			if (b.type != VK_DESCRIPTOR_TYPE_STORAGE_IMAGE && b.type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE)
				continue;
			const auto* d = descriptor(&b);
			if (!d || !d->resource || d->kind != Descriptor::Image)
				return false;
			for (auto* r : optical.warps)
				if (OverlapsResource(d->resource, r))
					return false;
			if (b.type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE)
			{
				if (optical.tensor || overlaps(d->resource))
					return false;
				optical.tensor = d->resource;
			}
		}
		return save();
	}

	if (!pipeline->finalComposition || !pipeline->optical || pipeline->packed != optical.packed || !optical.tensor || rootWords.size() != 18 ||
		rootWords[8] || rootWords[9] || rootWords[12] != optical.width || rootWords[13] != optical.height ||
		info.x != Groups(optical.width, 8) || info.y != Groups(optical.height, 8) || info.z != 1)
		return false;
	const auto* tensor = descriptor(binding(srv, 0));
	auto* output = color(uav, 0);
	if (!tensor || tensor->resource != optical.tensor || !output || overlaps(redirected ? route.target : output))
		return false;
	for (uint32_t i = 0; i < (optical.packed ? 3u : 4u); ++i)
		if (color(srv, 1 + i) != optical.warps[i])
			return false;

	// Use the resolved views from DispatchAt. This preserves signedness, layout, HUD
	// inputs and any direct/MFG target selected for this particular evaluation.
	const bool map = optical.mapSet && pipeline->mapComposition;
	VkWriteDescriptorSet updates[32]{};
	uint32_t n = 0;
	const auto addImage = [&](uint32_t slot, VkDescriptorType type, const VkDescriptorImageInfo* view)
	{
		updates[n++] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, slot, 0, 1, type, view };
	};
	const auto addBuffer = [&](uint32_t slot, const VkDescriptorBufferInfo* buf)
	{
		updates[n++] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, slot, 0, 1,
			VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, buf };
	};
	for (uint32_t i : { 0u, 3u, 4u, 8u, 9u, 10u, 11u, 12u })
	{
		if (map && (i == 3 || i == 4)) // the warps by motion vectors, which this pair doesn't store
			continue;
		const auto* view = image(srv, i == 4 && optical.packed ? 2 : i); // where the rewritten warp leaves it then (WarpSource)
		if (!view)
			return false;
		addImage(i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, view);
	}
	for (uint32_t i : { 5u, 6u, 7u })
	{
		const auto* d = buffer(i, i == 5 ? 320 : 80);
		if (!d)
			return false;
		addBuffer(i, &d->buffer);
	}
	addImage(14, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, image(uav, 0));
	addBuffer(17, &optical.flow);
	if (optical.sharp && optical.splat.buffer)
		addBuffer(18, &optical.splat);
	addImage(19, VK_DESCRIPTOR_TYPE_SAMPLER, &optical.sampler);
	addImage(20, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &optical.colors[0]);
	addImage(21, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &optical.colors[1]);
	if (map)
	{
		addImage(27, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &optical.maps[0]);
		addImage(28, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &optical.maps[1]);
		addImage(29, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &optical.motion);
		addImage(31, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &optical.noise);
	}
	// By quads, a thread for every 2 x 2 pixels, unless it adds the HUD's image itself or draws the debug squares. Sharper motion does add it
	const bool hudless = optical.sharp && rootWords[14] == TunedMap::AddedInterface;
	const bool quads = map && pipeline->quadComposition && (hudless || !(rootWords[14] >= 2 && rootWords[14] <= 5)) && !rootWords[15];
	HudImages images; // Cleaner UI
	const bool hud = quads && !hudless && device->uiPair && PrepareHud(images);
	const auto& frames = images.byBare ? images.game : images.made; // the ones that this composition goes by
	if (hud)
	{
		addImage(3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &frames.bare[0]); // with the map, XeFG's own aren't bound there
		addImage(4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &frames.bare[1]);
		addImage(13, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.sways[0]);
		addBuffer(32, &images.lists);
	}
	const auto write = [&]
	{
		const auto set = device->AllocateSet(pipeline->opticalSet);
		for (auto& update : updates)
			update.dstSet = set;
		if (set)
			device->vk.vkUpdateDescriptorSets(device->handle, n, updates, 0, nullptr);
		return set;
	};
	const auto set = write();
	if (!set)
		return false;
	// The interface goes over what XeFG makes of the frames without it by the shown ones
	const bool clean = hud && images.byBare && device->uiShown[0];
	const auto& colors = clean ? images.shown : optical.colors;
	auto over = set;
	if (clean)
	{
		for (uint32_t i = 0; i < 2; ++i)
		{
			addImage(11 + i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &colors[i]);
			addImage(20 + i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &colors[i]);
		}
		if (!(over = write()))
			return false;
	}

	uint32_t pc[MapWords]{};
	const auto* w = steps.front().words;
	std::copy_n(rootWords.data(), 18, pc);
	if (map)
		TunedMap::CompositionNumbers(w, pc);
	else
	{
		std::copy_n(w, 8, pc + 20);
		std::copy_n(w + 36, 12, pc + 28);
	}
	const auto sharper = hudless ? (optical.full ? pipeline->sharpFullHudless : pipeline->sharpHudless)[optical.columns]
		: optical.full ? pipeline->sharpFull[optical.columns] : optical.columns ? pipeline->sharpColumns : pipeline->sharpComposition;
	const bool sharp = optical.sharp && quads && sharper && optical.splat.buffer;
	if (optical.sharp && !sharp)
		return false;
	if (sharp)
	{
		pc[18] = w[16] + (optical.columns ? 1 : 0); // the splat's rows, and how many
		pc[19] = w[17];
		if (optical.full)
			std::copy_n(optical.jitter, 2, reinterpret_cast<float*>(pc + 16));
	}
	HudPasses passes{};
	const uint32_t tilesX = Groups(optical.width, 16), tilesY = Groups(optical.height, 16); // a group of the compositions by quads
	const auto prepare = [&](DispatchInfo& pass, VkPipeline kernel, UINT x, UINT y, VkBuffer indirect = VK_NULL_HANDLE)
	{
		addBuffer(32, &pass == &passes.bare ? &images.bareLists : &images.lists);
		pass = { kernel, pipeline->opticalLayout, write(), x, y, 1, indirect };
		return pass.set != VK_NULL_HANDLE;
	};
	if (hud)
	{
		passes.lists = images.lists.buffer;
		std::copy_n(pc, MapWords, passes.words);
		// The pair's stamp, and whether there's a mask of a pair before. By the game's image, whether there are the tiles of the one right
		// before: if it's only looked at, it doesn't matter
		passes.words[31] = uint32_t(device->uiPair % 255) + 1;
		if (images.byBare ? pipeline->barePair + 1 == device->uiPair : TunedMap::Remembered(pipeline->hudPair, device->uiPair))
			passes.words[31] += 256;
		// Which of its two counts of a pair TunedHudBare.comp writes and TunedHudTiles.comp reads: the image of its tiles' number
		std::copy_n(passes.words, MapWords, passes.bareWords);
		passes.bareWords[0] = 2 * (pipeline->barePair == device->uiPair ? pipeline->bareCurrent : pipeline->bareCurrent ^ 1);
		passes.bareWords[1] = 0;
		// Whether that one lists the tiles whose interface moves, v11.7's passes had a list there; the other counts, once per pair; and
		// whether the image is known to be of use, as the ones made here are. And whether XeFG has got the frames without interface
		if (images.byBare)
		{
			passes.bareWords[1] = 1 | (pipeline->barePair != device->uiPair ? 2 : 0) | (clean ? 12 : pipeline->bareWatch.known ? 4 : 0);
			std::copy_n(passes.bareWords, 2, passes.words);
		}
		else
		{
			passes.words[0] = 2 * (pipeline->hudPair == device->uiPair ? pipeline->hudCurrent : pipeline->hudCurrent ^ 1);
			passes.words[1] = 4;
		}
		if (images.game.bare[1].imageView && pipeline->barePair != device->uiPair)
		{
			n = 0;
			addImage(3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.game.bare[0]);
			addImage(4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.game.bare[1]);
			addImage(11, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.game.tiles[1]);
			addImage(14, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images.game.tiles[0]);
			addImage(16, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images.game.smalls[0]);
			addImage(20, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &colors[0]);
			addImage(21, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &colors[1]);
			if (!prepare(passes.bare, pipeline->hudBare, tilesX, tilesY))
				return false;
			passes.watched = images.bareLists.buffer;
			passes.counts = images.counts;
			std::ranges::copy(images.counted, passes.counted);
			pipeline->bareCurrent ^= 1;
			pipeline->barePair = device->uiPair;
			// How far the interface that moves went: the first two by the list, the third for each tile
			for (uint32_t i = 0; i < 3 && images.byBare; ++i)
			{
				n = 0;
				if (i == 0)
				{
					addImage(27, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &optical.maps[0]);
					addImage(28, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &optical.maps[1]);
				}
				if (i == 1)
				{
					addImage(3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.game.bare[0]);
					addImage(4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.game.bare[1]);
					addImage(19, VK_DESCRIPTOR_TYPE_SAMPLER, &optical.sampler);
					addImage(20, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &colors[0]);
					addImage(21, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &colors[1]);
				}
				if (i < 2)
				{
					addImage(8, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.game.smalls[1]);
					addImage(9, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.game.smalls[0]);
				}
				if (i > 0)
				{
					addImage(13, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.sways[i - 1]);
					addImage(15, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.game.tiles[0]);
				}
				addImage(14, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images.sways[i & 1]);
				if (!(i == 2 ? prepare(passes.spread, pipeline->swaySpread, Groups(tilesX, 8), Groups(tilesY, 8))
					: prepare(i ? passes.fine : passes.coarse, i ? pipeline->swayFine : pipeline->swayCoarse, HudListAt(TrialTiles), 0, images.lists.buffer)))
					return false;
			}
			if (images.byBare && pipeline->hudDrawn)
			{
				// What the game draws in both images, for the next real frame without interface
				n = 0;
				addImage(4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.given);
				addImage(19, VK_DESCRIPTOR_TYPE_SAMPLER, &optical.sampler);
				addImage(20, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &colors[0]);
				addImage(21, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &colors[1]);
				addImage(27, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &optical.maps[0]);
				addImage(28, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &optical.maps[1]);
				if (!prepare(passes.drawn, pipeline->hudDrawn, tilesX, Groups(tilesY, 4)))
					return false;
			}
		}
	}
	if (hud)
	{
		// The tiles, for each generated frame
		n = 0;
		addImage(8, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &frames.smalls[1]);
		addImage(9, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &frames.smalls[0]);
		addImage(13, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.sways[0]);
		addImage(15, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &frames.tiles[0]);
		addBuffer(17, &optical.flow);
		addImage(19, VK_DESCRIPTOR_TYPE_SAMPLER, &optical.sampler);
		addImage(27, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &optical.maps[0]);
		addImage(28, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &optical.maps[1]);
		if (!prepare(passes.tiles, pipeline->hudTilesBare, Groups(tilesX, 8), Groups(tilesY, 8)))
			return false;
		// The mask, the interface apart from the scene and the frames without it, with the first one of a pair
		if (!images.byBare && pipeline->hudPair != device->uiPair)
		{
			pipeline->hudRemembered = passes.words[31] >= 256;
			n = 0;
			addImage(8, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.layers[1]);
			addImage(13, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.masks[1]);
			addImage(14, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images.masks[0]);
			addImage(16, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images.tiles);
			addImage(19, VK_DESCRIPTOR_TYPE_SAMPLER, &optical.sampler);
			addImage(20, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &optical.colors[0]);
			addImage(21, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &optical.colors[1]);
			addImage(29, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &optical.motion);
			if (!prepare(passes.mask, pipeline->hudMask, tilesX, tilesY))
				return false;
			n = 0;
			addImage(8, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.wides[1]);
			addImage(11, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.ways[1]);
			addImage(13, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.masks[0]);
			addImage(14, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images.wides[0]);
			addImage(15, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.tiles);
			addImage(19, VK_DESCRIPTOR_TYPE_SAMPLER, &optical.sampler);
			if (!prepare(passes.grow, pipeline->hudGrow, Groups(optical.width, 32), Groups(optical.height, 32)))
				return false;
			n = 0;
			addImage(11, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.ways[1]);
			addImage(13, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.wides[0]);
			addImage(16, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images.ways[0]);
			if (!prepare(passes.trials, pipeline->hudNear, Groups(tilesX, 8), Groups(tilesY, 8)))
				return false;
			n = 0;
			addImage(8, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.layers[1]);
			addImage(11, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.ways[1]);
			addImage(13, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.wides[0]);
			addImage(14, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images.layers[0]);
			addImage(15, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.masks[0]);
			addImage(16, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images.ways[0]);
			addImage(19, VK_DESCRIPTOR_TYPE_SAMPLER, &optical.sampler);
			addImage(20, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &optical.colors[0]);
			addImage(21, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &optical.colors[1]);
			addImage(29, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &optical.motion);
			addImage(33, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images.scenes);
			if (!prepare(passes.layer, pipeline->hudLayer, HudListAt(TrialTiles), 0, images.lists.buffer))
				return false;
			// The newer frame, and the older one if there isn't one made with the pair right before
			for (uint32_t i = pipeline->hudPair && pipeline->hudPair + 1 == device->uiPair ? 1 : 0; i < 2; ++i)
			{
				n = 0;
				addImage(14, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images.written[i]);
				addImage(21, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &optical.colors[i]);
				if (!prepare(passes.raw[i], pipeline->hudRaw, Groups(optical.width, 8), Groups(optical.height, 8)))
					return false;
			}
			// The interface off the newer one, and then off the older one by what is known now
			for (uint32_t i = 0; i < (pipeline->hudRemembered ? 2u : 1u); ++i)
			{
				n = 0;
				if (i == 1)
					addImage(8, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.layers[1]);
				addImage(9, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.layers[0]);
				addImage(10, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.made.bare[i]);
				addImage(14, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images.written[i ^ 1]);
				addImage(15, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.masks[0]);
				addImage(19, VK_DESCRIPTOR_TYPE_SAMPLER, &optical.sampler);
				addImage(20, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &optical.colors[0]);
				addImage(21, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &optical.colors[1]);
				addImage(29, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &optical.motion);
				addImage(33, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images.scenes);
				if (!prepare(passes.made[i], pipeline->hudMade[i], HudListAt(TrialTiles), 0, images.lists.buffer))
					return false;
			}
			n = 0;
			addImage(2, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.ways[0]);
			addImage(3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.made.bare[0]);
			addImage(4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.made.bare[1]);
			addImage(11, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &images.made.tiles[1]);
			addImage(14, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images.made.tiles[0]);
			addImage(16, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &images.made.smalls[0]);
			addImage(19, VK_DESCRIPTOR_TYPE_SAMPLER, &optical.sampler);
			addImage(20, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &optical.colors[0]);
			addImage(21, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &optical.colors[1]);
			if (!prepare(passes.found, pipeline->hudBareMade, tilesX, tilesY))
				return false;
			Plugin::CleanUiPair(pipeline->hudRemembered);
			pipeline->hudCurrent ^= 1;
			pipeline->hudPair = device->uiPair;
		}
	}
	const uint32_t width = optical.width, height = optical.height;
	const bool packed = optical.packed;
	const auto plain = !sharp ? pipeline->quadList : optical.full ? pipeline->sharpFullList[optical.columns]
		: optical.columns ? pipeline->sharpColumnsList : pipeline->sharpList;
	FlushOptical(true, map, hud ? &passes : nullptr); // which forgets them
	if (hud)
	{
		// A tile is of one of the three: at the same time
		const auto tiles = [&](VkPipeline kernel, HudList list)
			{ Emit({ kernel, pipeline->opticalLayout, list == PlainTiles ? set : over, HudListAt(list), 0, 0, images.lists.buffer }, pc, MapWords); };
		tiles(plain, PlainTiles);
		tiles(images.byBare ? pipeline->quadBare : pipeline->quadMade, LayerTiles);
		if (images.byBare)
			tiles(pipeline->quadSway, MaskTiles);
	}
	else if (quads)
		Emit({ sharp ? sharper : pipeline->quadComposition, pipeline->opticalLayout, set, tilesX, tilesY, 1 }, pc, MapWords);
	else
		Emit({ map ? pipeline->mapComposition : pipeline->optical, pipeline->opticalLayout, set, info.x, info.y, info.z }, pc,
			map ? MapWords : OpticalWords);
	if (redirected)
		route.written = true;
	device->uiDone = hud && images.byBare;
	if (device->uiDone)
		device->uiRan = { pipeline, device->uiPair, CleanWith() };
	Plugin::options.sharpActive = sharp ? 2 : 0;
	Plugin::options.opticalActive = true;
	device->withoutOptical = 0;
	Plugin::CleanUiRuns(!hud ? Plugin::CleanUiWaits() : images.byBare ? (pipeline->bareWatch.known ? 2 : 3) : pipeline->hudRemembered); // without, all of the tiles are plain
	static std::atomic_bool logged = false;
	if (!logged.exchange(true))
		Log::Info("Optical warp in composition active, {}x{} {}", width, height, packed ? "8-bit" : "RGB10");
	static std::atomic_bool mapLogged = false;
	if (map && !mapLogged.exchange(true))
		Log::Info("Rewritten warp: motion map active, no warp stored, composition by {} (HUD mode {}, debug {})",
			quads ? "quads" : "pixels", rootWords[14], rootWords[15]);
	return true;
}

// A launch of the port's U-Net on CUDA kernels, between the copies at its ends: it reads and writes the port's own buffers, which share
// no memory with what waits, by their addresses. The first launches of a network write into new buffers, which have to be filled before:
// Record sees to those, and to the ones after the output or more than there's room for
bool CommandList::OpticalLaunch(const CudaKernel& kernel, uint32_t gridX, uint32_t gridY, std::span<const uint64_t> arguments)
{
	if (steps.empty() || steps.size() > 32 || !optical.unet || optical.tensor || arguments.size_bytes() > sizeof(Step::words))
		return false;
	{
		std::scoped_lock lock(device->mutex);
		if (!device->uninitialized.empty() || !device->unfilled.empty())
			return false;
	}
	Step& s = steps.emplace_back();
	s.info = { VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, gridX, gridY, 1 };
	s.count = uint32_t(arguments.size() * 2);
	memcpy(s.words, arguments.data(), arguments.size_bytes());
	s.own = s.waited = true;
	s.cuda = &kernel;
	return true;
}
