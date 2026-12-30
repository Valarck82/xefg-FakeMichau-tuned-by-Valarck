// Cleaner UI where something changes the colors after the game gives its image without interface, as RenoDX does: included by
// FrameGenerator.cpp. Nothing here runs, nor is anything created, until the image has turned out to differ from the shown one in most of
// what moves and not as another frame would (TunedMap::BareWatch). Then a few pixels of some real frames go to the CPU, a thread learns the
// change from them (TunedColors.h), and a pass gives the image with it to Cleaner UI's kernels, which know nothing of it. They look at it
// from the start: if it isn't right with that either, all goes back to the game's own. Once it has been right, what was learnt is kept, as
// what comes over the scene for a while, a menu, is of other colors

static void KeepForGpu(ComPtr<ID3D12Resource>& resource);

struct FrameGenerator::HudlessColors
{
	static constexpr uint32_t Pixels = 3600, Latency = 8; // of a frame, more or less, and real frames until the CPU reads them
	static constexpr uint32_t First = 5, Kept = 8, Every = 32; // frames that it learns from, at first and later on, and real frames between two
	static constexpr uint32_t Again = 128; // real frames until it's tried again, twice as many each time
	static constexpr uint32_t Long = 1024; // real frames of a map in use that make it a good one
	static constexpr uint32_t Resting = 16; // Every, while the map isn't right

	// What a thread learns, which may outlive the context
	struct Job
	{
		std::vector<TunedColors::Sample> samples;
		TunedColors::Map map;
		std::atomic_bool done = false;
	};

	uint64_t frame = 0, next = 0, due = 0, tryAt = 0, since = 0; // real frames. due: when what was taken last can be read, 0 if nothing was
	uint32_t failures = 0, unseen = 0, worse = 0, tries = 0; // unseen: times that it was learnt, but no interface was over it. tries: with the game's own in use
	bool learning = false, matching = false, grown = false;
	std::deque<std::vector<TunedColors::Sample>> frames;
	std::shared_ptr<Job> job;
	TunedColors::Map map, other; // the one in use, and the one before it, which may be right again: a scene and what a menu leaves of it
	uint32_t right = 0, otherRight = 0; // frames looked at that they were right for
	bool hasOther = false, instead = false; // instead: what is being learnt is because the one in use wasn't right
	ComPtr<ID3D12Resource> taken, back, words, otherWords; // the pixels, for the CPU, and the maps for the kernel
	uint32_t count[2]{}, step = 1;

	// again: it's still needed, and tried again by its own clock, in Again << later real frames. later: by default less and less often, but not
	// if there was nothing to learn from, as in a menu or a loading screen, which takes little to find out, nor if the last map was right for
	// long: that's what it may be now
	void Stop(bool again, int32_t later = -1)
	{
		if (matching && frame - since >= Long)
			failures = unseen = tries = 0;
		learning = matching = grown = hasOther = false;
		job.reset(), frames.clear(), due = 0; // nor what is on its way to the CPU, which is from before too
		KeepForGpu(otherWords), worse = right = 0;
		Plugin::hudlessTrust = 0;
		if (again)
		{
			tryAt = frame + (uint64_t(Again) << (later >= 0 ? later : (std::min)(int32_t(failures++), 3)));
			if (!Plugin::hudlessRough)
				Plugin::hudlessUnmatched = true;
		}
		Plugin::hudlessColors = again && !Plugin::hudlessRough ? Plugin::HudlessColors::Asked : Plugin::HudlessColors::Own;
	}

	void Swap() { std::swap(map, other), std::swap(words, otherWords), std::swap(right, otherRight); }
	static bool Right(const TunedColors::Map& map, const std::vector<TunedColors::Sample>& samples) { return map.Fits(samples) >= map.fits - 0.03f; }

	void Learn()
	{
		auto started = std::make_shared<Job>();
		for (const auto& samples : frames)
			started->samples.insert(started->samples.end(), samples.begin(), samples.end());
		try
		{
			PinThisModule();
			std::thread([started]
				{
					SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
					try
					{
						started->map = TunedColors::Learn(started->samples);
					}
					catch (const std::bad_alloc&)
					{
						started->map = {};
					}
					started->done.store(true, std::memory_order_release);
				}).detach();
			job = std::move(started), worse = 0;
		}
		catch (const std::system_error&)
		{
			job.reset();
		}
	}
};

static ComPtr<ID3D12Resource> CreateWords(ID3D12Device* device, uint64_t words, D3D12_HEAP_TYPE type, D3D12_RESOURCE_STATES state,
	D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE)
{
	ComPtr<ID3D12Resource> buffer;
	const D3D12_HEAP_PROPERTIES heap{ type };
	const D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, words * 4, 1, 1, 1, DXGI_FORMAT_UNKNOWN, { 1, 0 },
		D3D12_TEXTURE_LAYOUT_ROW_MAJOR, flags };
	if (FAILED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr, IID_PPV_ARGS(&buffer))))
		return nullptr;
	return buffer;
}

static bool Ensure(ID3D12Device* device, ComPtr<ID3D12Resource>& texture, const D3D12_RESOURCE_DESC& desc);

static void KeepForGpu(ComPtr<ID3D12Resource>& resource)
{
	if (resource)
		DeferredDestroy::Add(std::make_shared<ComPtr<ID3D12Resource>>(std::move(resource)));
}

// Records a pass over the shown image and the one without interface, both in XeFGInputState: with map, if there's one, and into target
void FrameGenerator::RecordHudless(ID3D12GraphicsCommandList* cmdList, Pass& pass, const Frame& frame, ID3D12Resource* map, ID3D12Resource* target,
	std::span<const uint32_t> constants, uint32_t x, uint32_t y)
{
	const uint32_t views = map ? 4 : 3, first = (pass.next++ % pass.sets) * views;
	const uint32_t increment = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	auto cpu = pass.heap->GetCPUDescriptorHandleForHeapStart();
	auto gpu = pass.heap->GetGPUDescriptorHandleForHeapStart();
	cpu.ptr += size_t(first) * increment;
	gpu.ptr += uint64_t(first) * increment;
	for (ID3D12Resource* image : { frame.backbuffer.Get(), frame.bare.Get() })
	{
		D3D12_SHADER_RESOURCE_VIEW_DESC read{ TypedFormat(image->GetDesc().Format), D3D12_SRV_DIMENSION_TEXTURE2D,
			D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING };
		read.Texture2D.MipLevels = 1;
		device->CreateShaderResourceView(image, &read, cpu);
		cpu.ptr += increment;
	}
	if (map)
	{
		D3D12_SHADER_RESOURCE_VIEW_DESC read{ DXGI_FORMAT_R32_TYPELESS, D3D12_SRV_DIMENSION_BUFFER, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING };
		read.Buffer = { 0, TunedColors::Words, 0, D3D12_BUFFER_SRV_FLAG_RAW };
		device->CreateShaderResourceView(map, &read, cpu);
		cpu.ptr += increment;
	}
	const auto desc = target->GetDesc();
	D3D12_UNORDERED_ACCESS_VIEW_DESC written{ desc.Format, D3D12_UAV_DIMENSION_TEXTURE2D };
	if (desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER)
	{
		written = { DXGI_FORMAT_R32_TYPELESS, D3D12_UAV_DIMENSION_BUFFER };
		written.Buffer = { 0, UINT(desc.Width / 4), 0, 0, D3D12_BUFFER_UAV_FLAG_RAW };
	}
	device->CreateUnorderedAccessView(target, nullptr, &written, cpu);

	ID3D12DescriptorHeap* heaps[] = { pass.heap.Get() };
	cmdList->SetDescriptorHeaps(1, heaps);
	cmdList->SetComputeRootSignature(pass.rootSignature.Get());
	cmdList->SetPipelineState(pass.pipeline.Get());
	cmdList->SetComputeRoot32BitConstants(0, UINT(constants.size()), constants.data(), 0);
	cmdList->SetComputeRootDescriptorTable(1, gpu);
	cmdList->Dispatch(x, y, 1);
}

// Once per real frame with an image without interface, which is in frame.bare. True: frame.matched is that image with the shown one's colors,
// to be used in its place
bool FrameGenerator::MatchHudless(ID3D12GraphicsCommandList* cmdList, Frame& frame)
{
	using State = Plugin::HudlessColors;
	const auto told = Plugin::hudlessColors.load();
	// In use as it is, but not as good as it could be: a few times, since nothing is cleaned while the other one is looked at
	const bool rough = told == State::Own && Plugin::hudlessRough;
	if (!context->colors && told != State::Asked && !rough)
		return false;
	if (!context->colors)
		context->colors = std::make_unique<HudlessColors>();
	auto& c = *context->colors;
	c.frame++;

	constexpr int32_t Another = 90; // of what moves that differs, in %: another screen, as in BareWatch
	if (c.matching && told == State::Refused)
	{
		if (const int32_t trust = Plugin::hudlessTrust; trust > 0)
		{
			Plugin::hudlessTrust = Plugin::hudlessShare >= Another ? (std::min)(trust, Plugin::Trusted - 1) : trust - 1;
			Plugin::hudlessColors = State::Matched; // it's looked at again
		}
		else
			c.Stop(true);
	}
	if (c.learning && told == State::Own && !rough)
		c.Stop(false);
	if (!c.matching && !c.learning && (told == State::Asked || (rough && c.tries < 3)) && c.frame >= c.tryAt)
		c.learning = true, c.next = c.frame, c.tries += rough;
	if (!c.matching && !c.learning)
		return false;

	const auto failed = [&](const char* what)
	{
		Log::Warn("Cleaner UI: {} for the HUDless image's colors couldn't be created, so it isn't adapted", what);
		c.Stop(true), c.tryAt = UINT64_MAX;
		return false;
	};
	for (auto [pass, blob, views] : { std::tuple{ &takePass, D3D12_SHADER_BYTECODE{ TunedTakeHudless, sizeof(TunedTakeHudless) }, 3u },
		std::tuple{ &matchPass, D3D12_SHADER_BYTECODE{ TunedMatchHudless, sizeof(TunedMatchHudless) }, 4u } })
	{
		if (pass->failed || (!pass->pipeline && FAILED(CreatePass(*pass, blob, views))))
			return failed("a shader");
	}
	if (!c.taken)
	{
		while (uint64_t(settings.width / c.step) * (settings.height / c.step) > HudlessColors::Pixels)
			c.step++;
		c.count[0] = settings.width / c.step, c.count[1] = settings.height / c.step;
		const uint64_t words = uint64_t(c.count[0]) * c.count[1] * 3;
		c.taken = CreateWords(device.Get(), words, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
		c.back = CreateWords(device.Get(), words, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
		if (!c.taken || !c.back)
			return failed("a buffer");
	}

	// What a frame gave, once the GPU is through with it
	if (c.due && c.frame >= c.due)
	{
		c.due = 0;
		const size_t count = size_t(c.count[0]) * c.count[1];
		const D3D12_RANGE read{ 0, count * sizeof(TunedColors::Sample) }, nothing{};
		void* data = nullptr;
		if (SUCCEEDED(c.back->Map(0, &read, &data)))
		{
			const auto* samples = static_cast<const TunedColors::Sample*>(data);
			c.frames.emplace_back(samples, samples + count);
			c.back->Unmap(0, &nothing);
			if (c.frames.size() > HudlessColors::Kept)
				c.frames.pop_front();
			if (c.matching)
			{
				const bool right = HudlessColors::Right(c.map, c.frames.back());
				c.worse = right ? 0 : c.worse + 1, c.right += right;
				if (c.worse && c.hasOther && HudlessColors::Right(c.other, c.frames.back()))
					c.Swap(), c.worse = 0;
			}
		}
	}

	// Learnt from a few frames, then once from more, and again whenever the game shows colors that there weren't
	const bool rests = c.matching && Plugin::hudlessTrust > 0 && Plugin::hudlessTrust < Plugin::Trusted;
	const bool more = c.matching && ((!c.grown && !c.worse && c.frames.size() == HudlessColors::Kept) || c.worse >= (rests ? HudlessColors::First : 2));
	if (!c.job && (more || (c.learning && c.frames.size() >= HudlessColors::First)))
	{
		c.grown = c.matching;
		if (rests) // they're of other colors than the ones before
			while (c.frames.size() > HudlessColors::First)
				c.frames.pop_front();
		c.instead = c.worse > 1;
		c.Learn();
		if (!c.job)
			return failed("a thread");
	}
	if (c.job && c.job->done.load(std::memory_order_acquire))
	{
		const auto job = std::exchange(c.job, nullptr);
		const auto& map = job->map;
		static uint32_t learnt = 0, missed = 0;
		const bool tells = c.learning && (map.Known() ? ++learnt <= 20 : std::has_single_bit(++missed)); // a menu may miss for minutes
		if (c.learning && (!map.Known() || map.Plain()))
		{
			if (tells)
				Log::Info("Cleaner UI: {}, {:.0f} % of the pixels ({} shades enough)", map.Known() ? "the HUDless image's colors are the frame's now" :
					"the HUDless image isn't the frame with other colors", map.fits * 100.0f, map.varied ? "with" : "without");
			c.Stop(!map.Known(), map.varied && Plugin::hudlessShare < Another ? -1 : 0);
			if (rough)
				c.tryAt = c.frame + HudlessColors::Long;
			return false;
		}
		if (c.learning && !map.over && map.Known())
		{
			if (tells)
				Log::Info("Cleaner UI: the HUDless image's colors are learnt, but no interface is seen over it. It's looked at again later");
			c.Stop(true, (std::min)(int32_t(c.unseen++ / 4), 3));
			return false;
		}
		if (map.Known())
		{
			auto upload = CreateWords(device.Get(), TunedColors::Words, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
			auto words = CreateWords(device.Get(), TunedColors::Words, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
			const D3D12_RANGE nothing{};
			void* data = nullptr;
			if (!upload || !words || FAILED(upload->Map(0, &nothing, &data)))
				return failed("a buffer");
			map.Pack(static_cast<uint32_t*>(data));
			upload->Unmap(0, nullptr);
			Barrier(cmdList, words.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
			cmdList->CopyBufferRegion(words.Get(), 0, upload.Get(), 0, TunedColors::Words * 4);
			Barrier(cmdList, words.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
			KeepForGpu(upload);
			// The one that was right for longer is kept: it's the scene's
			if (c.matching && c.instead && (!c.hasOther || c.right >= c.otherRight))
				c.Swap(), c.hasOther = true;
			KeepForGpu(c.words);
			c.words = std::move(words), c.map = map, c.right = 0;
			if (tells)
				Log::Info("Cleaner UI: something changes the colors after the HUDless image, by {:.1f} % in the mean. Learnt from {} pixels, {:.0f} % of them "
					"are as expected within {:.1f} %, and {:.0f} % of the detail around", map.moves * 100.0f, job->samples.size(), map.fits * 100.0f,
					map.slack * 100.0f, map.slackAround * 100.0f);
			if (c.learning)
				c.learning = false, c.matching = true, c.since = c.frame;
		}
	}

	if (!c.due && c.frame >= c.next && !(c.learning && c.job))
	{
		// Elsewhere each time, evenly
		const auto inside = [&](double by) { return uint32_t(std::fmod(double(c.frame) * by, 1.0) * c.step); };
		const uint32_t constants[7] = { settings.width, settings.height, c.count[0], c.count[1], inside(0.7548776662), inside(0.5698402910), c.step };
		Barrier(cmdList, c.taken.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
		RecordHudless(cmdList, takePass, frame, nullptr, c.taken.Get(), constants, (c.count[0] + 7) / 8, (c.count[1] + 7) / 8);
		Barrier(cmdList, c.taken.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
		cmdList->CopyBufferRegion(c.back.Get(), 0, c.taken.Get(), 0, uint64_t(c.count[0]) * c.count[1] * sizeof(TunedColors::Sample));
		Barrier(cmdList, c.taken.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
		c.due = c.frame + HudlessColors::Latency;
		c.next = c.learning ? c.due : c.frame + (c.worse || rests ? HudlessColors::Resting : HudlessColors::Every);
	}
	if (!c.matching)
		return false;

	const D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, settings.width, settings.height, 1, 1, DXGI_FORMAT_R10G10B10A2_UNORM,
		{ 1, 0 }, D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };
	if (!Ensure(device.Get(), frame.matched, desc))
		return failed("an image");
	const uint32_t constants[2] = { settings.width, settings.height };
	Barrier(cmdList, frame.matched.Get(), XeFGInputState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
	RecordHudless(cmdList, matchPass, frame, c.words.Get(), frame.matched.Get(), constants, (settings.width + 7) / 8, (settings.height + 7) / 8);
	Barrier(cmdList, frame.matched.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, XeFGInputState);
	return true;
}
