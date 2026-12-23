// Included inside D3D12OnVk.cpp after CommandList. Debug's "Measure and save frames" (TunedMeasure.inl runs it):
// the real numbers XeFG works with in some evaluations, to files, so that its warp, its networks and its composition can
// be run again away from the game with other kernels or settings, and their images compared.
// Of a shot's evaluations:
//   warp (42068B)          every generated frame: buffers and constants; a pair's first one: its textures too
//   with Shot::all, in a pair's first generated frame, also: the U-Net's input the warp writes, what the composition (6108B)
//   reads but the warps, and writes, and what the dll's kernels before the warp (flow nets, splat) leave in their buffers
// While a shot is recorded the optical path is off, so that XeFG's passes run whole

struct FrameCapture
{
	struct Header
	{
		uint32_t magic = 0x43474644; // "DFGC"
		uint32_t shot, frame, slot, slots; // frame: real ones since the shot's first; slot: position in the pair, of slots
		uint32_t shader;                   // bytes of XeFG's, 0 one of the dll's
		uint32_t dispatch;                 // of those saved in its evaluation
		uint32_t groups[3];
		uint32_t kind, index;              // 0 SRV, 1 UAV, 2 constant buffer, 3 root constants; its register
		uint32_t format;                   // VkFormat, 0 a buffer
		uint32_t width, height, layers;
		uint32_t repeat = 0;               // the bytes are those of the file's item of this number, from 1, and none follow
		uint32_t reserved = 0;
		uint64_t bytes;
	};
	static_assert(sizeof(Header) == 80);

	struct Item
	{
		Header header;
		VkBuffer buffer = VK_NULL_HANDLE;
		VkDeviceMemory memory = VK_NULL_HANDLE;
		const uint8_t* data = nullptr;
		std::vector<uint32_t> words; // instead of a buffer
	};

	static constexpr uint32_t Wait = 64;                // evaluations until the GPU is surely done, as Device::PoolRing
	static constexpr uint64_t PartBytes = 20'000'000;   // the files are to be sent by chat
	static constexpr uint64_t TensorBytes = 8 << 20;    // the dll's kernels' largest buffer saved
	static constexpr uint64_t MostBytes = 64 << 20;

	D3D12OnVk::Shot shot;
	uint32_t slot = 0, slots = 1, dispatch = 0;
	bool warped = false; // the evaluation's warp was recorded

	Device* device = nullptr; // the items'
	std::vector<Item> items;
	uint32_t age = 0;

	void Clear()
	{
		for (auto& item : items)
		{
			device->vk.vkDestroyBuffer(device->handle, item.buffer, nullptr);
			device->vk.vkFreeMemory(device->handle, item.memory, nullptr);
		}
		items.clear();
		device = nullptr;
		age = 0;
	}

	void Write(const std::filesystem::path& folder)
	{
		const uint32_t number = items.front().header.shot;
		std::ofstream out;
		uint32_t part = 0;
		uint64_t room = 0, total = 0;
		bool good = true;
		const auto put = [&](const void* data, uint64_t size)
			{
				auto bytes = static_cast<const char*>(data);
				total += size;
				while (size && good)
				{
					if (!room)
					{
						if (out.is_open())
							out.close();
						out.open(folder / std::format(L"frames_{}_{:02}.bin", number, ++part), std::ios::binary | std::ios::trunc);
						room = PartBytes;
					}
					const uint64_t now = std::min(size, room);
					good = bool(out.write(bytes, std::streamsize(now)));
					bytes += now, size -= now, room -= now;
				}
			};

		std::vector<std::pair<uint64_t, uint64_t>> written; // hash and bytes of every item
		for (auto& item : items)
		{
			const void* data = item.data ? static_cast<const void*>(item.data) : item.words.data();
			const uint64_t bytes = item.header.bytes;
			uint64_t hash = 0xCBF29CE484222325, word = 0;
			for (uint64_t at = 0; at < bytes; at += 8)
			{
				std::memcpy(&word, static_cast<const uint8_t*>(data) + at, size_t(std::min<uint64_t>(8, bytes - at)));
				hash = (hash ^ word) * 0x100000001B3;
				hash ^= hash >> 32;
			}
			const std::pair<uint64_t, uint64_t> same{ hash, bytes };
			const auto it = std::find(written.begin(), written.end(), same);
			item.header.repeat = it == written.end() ? 0 : uint32_t(it - written.begin()) + 1;
			written.push_back(same);

			put(&item.header, sizeof(item.header));
			if (!item.header.repeat)
				put(data, bytes);
		}
		if (good && out.flush())
			Log::Info("Frame capture: shot {} saved, {} items, {} bytes in {} files", number, items.size(), total, part);
		else
			Log::Warn("Frame capture: writing shot {} failed", number);
	}
} capture;

void DropCapture(const Device* device)
{
	if (capture.device == device)
		capture.Clear();
}

// After XeFG's or the dll's dispatch of list's pipeline. output: where the composition really wrote
void SaveDispatch(CommandList& list, Resource* output, UINT x, UINT y, UINT z)
{
	auto& c = capture;
	const auto& pso = *list.pipeline;
	const bool whole = c.shot.all && !c.slot;
	if (pso.own ? !whole || c.warped : pso.warp ? false : !pso.finalComposition || !whole)
		return;
	if (pso.warp)
		c.warped = true;

	auto* device = list.device;
	if (c.device && c.device != device)
		return;
	auto& vk = device->vk;
	FrameCapture::Header base{};
	base.shot = c.shot.number, base.frame = c.shot.frame, base.slot = c.slot, base.slots = c.slots;
	base.shader = pso.size;
	base.dispatch = c.dispatch++;
	base.groups[0] = x, base.groups[1] = y, base.groups[2] = z;

	// What was written since the last barrier, for the copies to read
	Barrier(device, list.cmd);

	const auto add = [&](uint32_t kind, uint32_t index, uint64_t bytes, uint32_t format, VkExtent3D size) -> VkBuffer
	{
		if (!bytes || bytes > FrameCapture::MostBytes)
			return VK_NULL_HANDLE;
		FrameCapture::Item item{ base };
		auto& h = item.header;
		h.kind = kind, h.index = index, h.format = format, h.bytes = bytes;
		h.width = size.width, h.height = size.height, h.layers = size.depth;

		VkBufferCreateInfo info{ VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
		info.size = bytes;
		info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
		if (vk.vkCreateBuffer(device->handle, &info, nullptr, &item.buffer) != VK_SUCCESS)
			return VK_NULL_HANDLE;
		VkMemoryRequirements reqs;
		vk.vkGetBufferMemoryRequirements(device->handle, item.buffer, &reqs);
		uint8_t* mapped = nullptr;
		item.memory = device->Allocate(reqs.size, D3D12_HEAP_TYPE_READBACK, reqs.memoryTypeBits, &mapped);
		if (!item.memory || !mapped ||
			vk.vkBindBufferMemory(device->handle, item.buffer, item.memory, 0) != VK_SUCCESS)
		{
			vk.vkDestroyBuffer(device->handle, item.buffer, nullptr);
			vk.vkFreeMemory(device->handle, item.memory, nullptr);
			return VK_NULL_HANDLE;
		}
		item.data = mapped;
		c.device = device;
		c.items.push_back(std::move(item));
		return c.items.back().buffer;
	};

	if (!list.rootWords.empty() && pso.rootWords)
	{
		FrameCapture::Item item{ base };
		item.header.kind = 3;
		item.words.assign(list.rootWords.begin(), list.rootWords.begin() + std::min<size_t>(list.rootWords.size(), pso.rootWords));
		item.header.bytes = item.words.size() * 4;
		c.device = device;
		c.items.push_back(std::move(item));
	}

	constexpr D3D12_DESCRIPTOR_RANGE_TYPE Types[] = { D3D12_DESCRIPTOR_RANGE_TYPE_SRV, D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
		D3D12_DESCRIPTOR_RANGE_TYPE_CBV };
	for (uint32_t kind = 0; kind < 3; kind++)
	{
		for (uint32_t i = 0; i < 16; i++)
		{
			const Binding* b = RegisterBinding(pso, *list.rootSignature, Types[kind], i);
			if (!b || b->parameter >= list.tables.size() || !list.tables[b->parameter])
				continue;
			// The warps: made again from the rest
			if ((pso.warp && kind == 1 && (i || !whole)) || (pso.finalComposition && !kind && i >= 1 && i <= 4))
				continue;

			Resource* r = nullptr;
			uint64_t offset = 0, bytes = 0;
			const Descriptor* d = nullptr;
			if (b->parameter < pso.rootDescriptors.size() && pso.rootDescriptors[b->parameter])
			{
				if ((r = device->FindAddress(list.tables[b->parameter], offset)))
					bytes = r->desc.Width - offset;
			}
			else
			{
				d = &DescriptorAt(list.tables[b->parameter] + b->offset * sizeof(Descriptor));
				if (d->kind == Descriptor::Empty)
					continue;
				r = d->resource;
				offset = d->buffer.offset, bytes = d->buffer.range;
			}
			if (!r)
				continue;

			if (r->buffer)
			{
				bytes = std::min(bytes, r->desc.Width > offset ? r->desc.Width - offset : 0);
				if (kind == 2)
					bytes = std::min<uint64_t>(bytes, 65536);
				// The dll's kernels: what they write, not the weights they read
				if (pso.own && (kind != 1 || bytes > FrameCapture::TensorBytes))
					continue;
				if (const VkBuffer to = add(kind, i, bytes & ~3ull, 0, { uint32_t(bytes / 4), 1, 1 }))
				{
					const VkBufferCopy region{ offset, 0, bytes & ~3ull };
					vk.vkCmdCopyBuffer(list.cmd, r->buffer, to, 1, &region);
				}
				continue;
			}

			if (!d || d->kind != Descriptor::Image || (pso.warp && c.slot))
				continue;
			if (kind == 1 && pso.finalComposition && output)
				r = output;
			const auto layout = Layout(r);
			if (r->desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || r->desc.SampleDesc.Count > 1 ||
				(layout != VK_IMAGE_LAYOUT_GENERAL && layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL))
				continue;
			const uint32_t mip = r == d->resource ? d->key.baseMip : 0, layer = r == d->resource ? d->key.baseLayer : 0;
			const VkExtent3D size{ std::max(1u, uint32_t(r->desc.Width) >> mip), std::max(1u, r->desc.Height >> mip), 1 };
			const uint32_t layers = std::clamp(r == d->resource ? d->key.layers : 1u, 1u, r->layers - layer);
			bytes = uint64_t(size.width) * size.height * layers * r->format->bytes;
			if (pso.own && bytes > FrameCapture::TensorBytes)
				continue;
			if (const VkBuffer to = add(kind, i, bytes, r->format->vk, { size.width, size.height, layers }))
			{
				VkBufferImageCopy region{};
				region.imageSubresource = { Aspect(r->format->vk), mip, layer, layers };
				region.imageExtent = size;
				vk.vkCmdCopyImageToBuffer(list.cmd, r->image, layout, to, 1, &region);
			}
		}
	}

	// Nothing after may write what the copies still read, and the CPU reads them later
	const VkMemoryBarrier host{ VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT };
	vk.vkCmdPipelineBarrier(list.cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT |
		VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &host, 0, nullptr, 0, nullptr);
}
