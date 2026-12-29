// Included inside D3D12OnVk.cpp after TunedWarp.inl. XeFG's motion vector splat for games with inverted depth (4004B) with half the
// writes (shaders/tuned/TunedSplat.comp): one column of cells per vector instead of two, in rows a cell longer, and whoever reads a cell takes
// the maximum of it and the next one. The result is XeFG's, to the bit, but only the motion maps (TunedWarp.inl, and FakeMichau's by
// D3D12OnVk::ColumnsForMap) know how to read it.
// So it goes ahead once a warp has gone by the map all the way to the composition, reading the same buffer, and XeFG's splat runs after
// all, on a buffer cleared again, as soon as anything else reads or writes there: another warp, a shader of XeFG's that isn't known, a
// copy. While the network's kernels are being created no warp gets there, and that doesn't count.
#include "shaders/tuned/TunedSplatSpv.h"

constexpr uint32_t SplatWords = 10; // XeFG's root constants, which the kernel takes as they are

bool CreateColumnSplat(PipelineState& pso, const RootSignature& rs)
{
	constexpr auto srv = D3D12_DESCRIPTOR_RANGE_TYPE_SRV, uav = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
	const auto *motion = RegisterBinding(pso, rs, srv, 0), *depth = RegisterBinding(pso, rs, srv, 1), *out = RegisterBinding(pso, rs, uav, 0);
	if (!motion || !depth || !out || pso.bindings.size() != 3 || motion->type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
		depth->type != VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || out->type != VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER || rs.rootWords < SplatWords)
		return false;

	auto& vk = pso.device->vk;
	const auto handle = pso.device->handle;
	const VkDescriptorSetLayoutBinding entries[] = { { 0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT },
		{ 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT },
		{ 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT } };
	VkDescriptorSetLayoutCreateInfo setInfo{ VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO };
	setInfo.bindingCount = uint32_t(std::size(entries));
	setInfo.pBindings = entries;
	if (vk.vkCreateDescriptorSetLayout(handle, &setInfo, nullptr, &pso.columnSet) != VK_SUCCESS)
		return false;
	const VkPushConstantRange words{ VK_SHADER_STAGE_COMPUTE_BIT, 0, SplatWords * 4 };
	VkPipelineLayoutCreateInfo info{ VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
	info.setLayoutCount = info.pushConstantRangeCount = 1;
	info.pSetLayouts = &pso.columnSet;
	info.pPushConstantRanges = &words;
	return vk.vkCreatePipelineLayout(handle, &info, nullptr, &pso.columnLayout) == VK_SUCCESS &&
		CreateVariant(pso, pso.columnLayout, Rdna2Splat, pso.columnSplat);
}

// XeFG's splat as set up on the list, by columns instead. False: XeFG's has to run. used: the pass's memory, null if it isn't known
bool CommandList::ColumnSplat(const DispatchInfo& info, std::span<const VkWriteDescriptorSet> writes, const std::vector<TunedWaits::Memory>* used)
{
	auto& pso = *pipeline;
	auto& columns = device->columns;
	const bool clear = std::exchange(columns.clear, false);
	if (!columns.on || !clear || !columns.mapped || !pso.columnSplat || columns.undone >= Device::Columns::MostUndone || allocator || !steps.empty() ||
		capturing || Plugin::options.profile || !Plugin::options.opticalCompose || !Plugin::options.fastWarp || rootWords.size() < SplatWords ||
		rootWords.size() > std::size(columns.xefg.words))
		return false;
	// The sharp blend in a pass of its own reads XeFG's splat every frame: ours would be redone each time, and turn itself off. FakeMichau's goes
	// by his motion map, which has a kernel for ours
	if (Plugin::options.sharpBlend && Plugin::options.sharpActive == 1 && !(device->sharpAlone && columns.sharpMapped))
		return false;
	const auto* w = rootWords.data();
	const auto [width, height] = device->grid;
	if (w[0] != width || w[1] != height || w[2] != width || w[3] != height || info.x < (width + 7) / 8 || info.y < (height + 7) / 8 ||
		info.z != 1)
		return false;

	constexpr auto srv = D3D12_DESCRIPTOR_RANGE_TYPE_SRV, uav = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
	const auto* out = RegisterBinding(pso, *rootSignature, uav, 0);
	if (!out || out->parameter >= pso.rootDescriptors.size() || pso.rootDescriptors[out->parameter] || !tables[out->parameter])
		return false;
	const Descriptor& target = DescriptorAt(tables[out->parameter] + out->offset * sizeof(Descriptor));
	if (target.resource != columns.buffer || target.buffer.offset != columns.offset)
		return false;

	VkWriteDescriptorSet updates[3]{};
	for (uint32_t i = 0; i < 2; ++i)
	{
		const auto* b = RegisterBinding(pso, *rootSignature, srv, i);
		const auto write = std::ranges::find_if(writes, [&](const auto& x) { return b && x.dstBinding == b->binding; });
		if (write == writes.end() || !write->pImageInfo->imageView)
			return false;
		updates[i] = *write;
	}
	const VkDescriptorBufferInfo cells{ columns.buffer->buffer, columns.offset, columns.Bytes(width, height) };
	updates[2] = { VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &cells };
	const VkDescriptorSet set = device->AllocateSet(pso.columnSet);
	if (!set)
		return false;
	for (uint32_t i = 0; i < 3; ++i)
		updates[i].dstSet = set, updates[i].dstBinding = i;
	device->vk.vkUpdateDescriptorSets(device->handle, 3, updates, 0, nullptr);

	if (!used || device->waits.Needed(*used))
		Settle(device, cmd);
	Emit({ pso.columnSplat, pso.columnLayout, set, (width + 15) / 16, (height + 7) / 8, 1 }, w, SplatWords, used);
	columns.splatted = columns.buffer;
	Plugin::options.columnSplatActive = true;
	columns.width = width, columns.height = height;
	columns.xefg = { info, uint32_t(rootWords.size()) };
	std::copy_n(w, rootWords.size(), columns.xefg.words);
	static std::atomic_bool logged = false;
	if (!logged.exchange(true))
		Log::Info("Faster splat: active, a grid of {}x{}", width, height);
	return true;
}

// Something else than the motion map needs what XeFG's splat leaves
void CommandList::UndoColumns()
{
	auto& columns = device->columns;
	const Resource* buffer = std::exchange(columns.splatted, nullptr);
	if (!buffer)
		return;
	columns.mapped = columns.sharpMapped = false;
	Plugin::options.columnSplatActive = false;
	Barrier(device, cmd);
	device->vk.vkCmdFillBuffer(cmd, buffer->buffer, columns.offset, columns.Bytes(columns.width, columns.height), 0);
	device->unflushed |= VK_ACCESS_TRANSFER_WRITE_BIT;
	Barrier(device, cmd);
	Emit(columns.xefg.info, columns.xefg.words, columns.xefg.count);
	Barrier(device, cmd);
	// Twice the work, so not for long. Turning the option off and on tries again
	if (++columns.undone == Device::Columns::MostUndone)
		Log::Info("Faster splat: something else than the motion map reads the splat here, XeFG's own from now on");
}
