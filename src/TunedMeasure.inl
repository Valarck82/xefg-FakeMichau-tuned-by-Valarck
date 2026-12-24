// Included inside Timing.cpp. Debug's "Measure and save frames": a minute or two that measure what each speed-up
// saves on this GPU in this place of the game, and saves real frames (TunedCapture.inl) to try changes away from the game.
//   - 5 s to close the menu
//   - a shot of two real frames with everything the frame capture has
//   - each speed-up off and on in turns, in blocks of a few real frames, off on on off, so that what the game itself changes
//     meanwhile falls on both sides. The other settings stay as they are
//   - a second shot, only what the warp reads
//   - the per-dispatch profile, once
// Stopped before, it reports the speed-ups it was through with.
// Then the settings go back to what they were and the log is copied next to the frames, in xefg_data. Nothing here is
// written to OptiScaler.ini
using Clock = std::chrono::steady_clock;

struct Speedup
{
	const char* name;
	std::atomic_bool* flag;       // off and on, or
	std::atomic<int32_t>* number; // its values for them
	int32_t off, on;
	const std::atomic_bool* offer = nullptr; // what the device and the mode can take of it, null: always

	int32_t Get() const { return flag ? int32_t(flag->load()) : number->load(); }
	void Set(int32_t value) const
	{
		if (flag)
			*flag = value != 0;
		else
			*number = value;
	}
};

const Speedup Speedups[] = { // the newest first, for who stops it before the end
	{ "Cleaner UI", &Plugin::options.cleanUi, nullptr, 0, 1, &Plugin::offers.cleanUi }, // costs instead of saving, as the next
	{ "Sharper motion", &Plugin::options.sharpBlend, nullptr, 0, 1, &Plugin::offers.defaultNetwork },
	{ "Faster networks", &Plugin::options.fastNetworks, nullptr, 0, 1, &Plugin::offers.fastNetworks },
	{ "Rewritten warp", &Plugin::options.fastWarp, nullptr, 0, 1, &Plugin::offers.ownPasses },
	{ "Skip unneeded waits", &Plugin::options.skipWaits, nullptr, 0, 1, &Plugin::offers.skipWaits },
	{ "Faster splat", &Plugin::options.columnSplat, nullptr, 0, 1, &Plugin::offers.columnSplat },
	{ "Optical warp in composition", &Plugin::options.opticalCompose, nullptr, 0, 1, &Plugin::offers.ownPasses },
	{ "Direct output", nullptr, &Plugin::options.directOutput, 0, 2 },
	{ "Optimize MFG copies", &Plugin::options.mfgCopies, nullptr, 0, 1 },
	{ "Reuse U-Net deep layers, 1 of every 2", nullptr, &Plugin::options.deepReuse, 1, 2, &Plugin::offers.reuse },
	{ "Reuse refinement flow net, 1 of every 2", nullptr, &Plugin::options.refineReuse, 1, 2, &Plugin::offers.reuse },
};

struct Measuring
{
	static constexpr uint32_t Count = uint32_t(std::size(Speedups));
	static constexpr uint32_t Blocks = 16;   // per speed-up, half of them on
	static constexpr uint32_t Warm = 2;      // before them, one off and one on, not measured: the kernels get compiled
	static constexpr uint32_t Settle = 4;    // real frames of a block that aren't measured
	static constexpr uint32_t Measured = 12; // and that are: whole turns of the reuses of 1 of every 2, 3, 4 and 6
	static constexpr auto KernelTime = std::chrono::seconds(10); // at most until a block's kernels are created, once
	static constexpr auto MenuTime = std::chrono::seconds(5);
	static constexpr auto ProfileTime = std::chrono::seconds(12); // it reports every 10

	enum class Phase
	{
		Menu,
		FirstShot,
		Compare,
		SecondShot,
		Profile,
	};

	struct Block
	{
		double gpu = 0.0, interval = 0.0; // ms
		uint32_t evaluations = 0, frames = 0;
	};

	std::atomic_bool start = false, stop = false, running = false, done = false;
	std::atomic<uint32_t> percent = 0;

	Phase phase = Phase::Menu;
	Clock::time_point since, last;
	uint32_t frame = 0;                // of the phase or, comparing, of the block
	uint32_t speedup = 0, block = 0;
	Block results[Count][Blocks];
	Block* open = nullptr;             // the current real frame's
	std::pair<uint64_t, Block*> tags[256]; // the blocks of the last real frames, by their number
	int32_t saved[Count] = {};
	bool savedProfile = false;
	bool waits = true;                 // for the kernels
	bool restore = false;              // the last real frame was a speed-up's last one
	D3D12OnVk::Shot shot;

	static bool On(uint32_t b) { return b % 4 == 1 || b % 4 == 2; }

	// Past the speed-ups that this device or mode has no use for, which the tab doesn't show either
	void SkipUnoffered()
	{
		while (speedup < Count && Speedups[speedup].offer && !*Speedups[speedup].offer)
			speedup++;
	}

	// Its blocks have GPU times
	bool WasMeasured(uint32_t i) const { return std::ranges::any_of(results[i], [](const Block& b) { return b.evaluations; }); }

	void Restore()
	{
		for (uint32_t i = 0; i < Count; i++)
			Speedups[i].Set(saved[i]);
	}

	void Next(Phase next, Clock::time_point now)
	{
		phase = next;
		since = now;
		frame = 0;
	}

	void Begin(Clock::time_point now)
	{
		std::error_code error;
		const auto& folder = Timing::MeasureFolder();
		std::filesystem::create_directories(folder, error);
		// An earlier measure's frames, which may be more files than this one's
		std::vector<std::filesystem::path> old;
		for (std::filesystem::directory_iterator it(folder, error), end; !error && it != end; it.increment(error))
			if (const auto name = it->path().filename().wstring(); name.starts_with(L"frames_") && name.ends_with(L".bin"))
				old.push_back(it->path());
		for (const auto& file : old)
			std::filesystem::remove(file, error);

		for (uint32_t i = 0; i < Count; i++)
			saved[i] = Speedups[i].Get();
		savedProfile = Plugin::options.profile;
		Plugin::options.profile = false;
		for (auto& row : results)
			std::ranges::fill(row, Block{});
		std::ranges::fill(tags, std::pair<uint64_t, Block*>{});
		speedup = block = 0;
		open = nullptr;
		waits = true;
		last = now;
		percent = 0;
		running = true;
		Next(Phase::Menu, now);
		const auto& o = Plugin::options;
		Log::Info("Measure: started. Deep reuse {}, coarse {}, refinement {}, staggered {}, U-Net scale {}, side frames at 1/2 {}, "
			"reduced inputs {}, shared flows {}, direct output {}, MFG copies {}, optical {}, rewritten warp {}, faster networks {}, "
			"skip waits {}, faster splat {}, sharper motion {}, cleaner UI {}",
			o.deepReuse.load(), o.coarseReuse.load(), o.refineReuse.load(), o.reuseStagger.load(), o.unetScale.load(),
			o.unetSideHalf.load(), o.halfInputs.load(), o.shareFlows.load(), o.directOutput.load(), o.mfgCopies.load(),
			o.opticalCompose.load(), o.fastWarp.load(), o.fastNetworks.load(),
			o.skipWaits.load(), o.columnSplat.load(), o.sharpBlend.load(), o.cleanUi.load());
	}

	void End(bool finished)
	{
		Restore();
		Plugin::options.profile = savedProfile;
		restore = false;
		shot = {};
		open = nullptr;
		running = false;
		if (!finished)
		{
			Log::Info("Measure: stopped at {} %, {} of {} speed-ups measured", percent.load(), speedup, Count);
			if (!speedup)
				return;
		}
		Report(speedup);
		std::error_code error;
		std::filesystem::copy_file(ThisModulePath().replace_extension(L".log"), Timing::MeasureFolder() / L"log.txt",
			std::filesystem::copy_options::overwrite_existing, error);
		if (error)
			Log::Warn("Measure: the log couldn't be copied to xefg_data ({})", error.value());
		percent = 100;
		done = true;
	}

	// ms per real frame of a block, 0 without the times of at least half of it
	static double Gpu(const Block& b, double perFrame)
	{
		return b.evaluations && b.evaluations * 2 >= b.frames * perFrame ? b.gpu / b.evaluations * perFrame : 0.0;
	}
	static double Interval(const Block& b) { return b.frames ? b.interval / b.frames : 0.0; }

	// Generated frames per real one so far, 0 if no GPU times came in
	double PerFrame() const
	{
		uint64_t evaluations = 0, frames = 0;
		for (const auto& row : results)
			for (const auto& b : row)
				evaluations += b.evaluations, frames += b.frames;
		return evaluations && frames ? std::round(double(evaluations) / double(frames)) : 0.0;
	}

	// The line of a speed-up
	std::string Row(uint32_t i, double perFrame) const
	{
		// Each block on against the one off beside it
		const auto line = [&](auto value)
			{
				double off = 0.0, on = 0.0, sum = 0.0, squares = 0.0;
				uint32_t pairs = 0;
				for (uint32_t p = 0; p < Blocks / 2; p++)
				{
					const double a = value(results[i][2 * p]), b = value(results[i][2 * p + 1]);
					// Stopped before the times of one of the two came in
					if (a <= 0.0 || b <= 0.0)
						continue;
					const double x = On(2 * p) ? b : a, y = On(2 * p) ? a : b;
					off += x, on += y, sum += y - x, squares += (y - x) * (y - x);
					pairs++;
				}
				if (pairs < 2)
					return std::string("too few times");
				const double mean = sum / pairs, spread = std::max(squares / pairs - mean * mean, 0.0);
				return std::format("{:.3f} off, {:.3f} on, {:+.3f} +- {:.3f}{}", off / pairs, on / pairs, mean,
					std::sqrt(spread / (pairs - 1)), pairs < Blocks / 2 ? std::format(" ({} of {} pairs)", pairs, Blocks / 2) : "");
			};
		return std::format("{}: {}; frames: {}", Speedups[i].name, line([&](const Block& b) { return Gpu(b, perFrame); }),
			line([](const Block& b) { return Interval(b); }));
	}

	// Of the first count speed-ups
	void Report(uint32_t count) const
	{
		const double perFrame = PerFrame();
		if (!perFrame)
		{
			Log::Warn("Measure: no GPU times came in");
			return;
		}
		Log::Info("Measure: GPU ms per real frame ({} generated), and ms from a real frame to the next. The difference is on - off, "
			"+- its standard error", perFrame);
		for (uint32_t i = 0; i < count; i++)
			if (WasMeasured(i))
				Log::Info("Measure: {}", Row(i, perFrame));
			else
				Log::Info("Measure: {}: not measured", Speedups[i].name);
	}

	// A real frame begins, before anything of it is recorded
	void Step(uint64_t number)
	{
		const bool stopping = stop.exchange(false);
		if (!running)
		{
			if (start.exchange(false) && !stopping)
				Begin(Clock::now());
			return;
		}
		start = false;
		if (stopping)
			return End(false);

		const auto now = Clock::now();
		if (open)
			open->interval += std::chrono::duration<double, std::milli>(now - last).count(), open->frames++;
		last = now;
		open = nullptr;
		shot = {};
		if (std::exchange(restore, false))
			Restore();

		switch (phase)
		{
		case Phase::Menu:
			if (now - since >= MenuTime)
				Next(Phase::FirstShot, now);
			break;

		case Phase::FirstShot:
		case Phase::SecondShot:
		{
			const bool first = phase == Phase::FirstShot;
			// Two real frames in a row, then until they're written
			if (!frame)
				Log::Info("Measure: recording shot {}", first ? 1 : 2);
			if (frame < 2)
				shot = { first ? 1u : 2u, frame, first && !frame };
			else if (frame > 4 && !D3D12OnVk::CapturePending())
			{
				Next(first ? Phase::Compare : Phase::Profile, now);
				percent = first ? 10 : 80;
				if (first)
					SkipUnoffered(); // some always are
				Plugin::options.profile = !first;
				break;
			}
			frame++;
			break;
		}

		case Phase::Compare:
		{
			if (!frame)
			{
				since = now;
				Speedups[speedup].Set(On(block < Warm ? block : block - Warm) ? Speedups[speedup].on : Speedups[speedup].off);
			}
			if (frame < Settle)
			{
				// Until the kernels it needs are there
				if (waits && now - since >= KernelTime)
				{
					waits = false;
					Log::Warn("Measure: \"{}\" waited too long for its kernels, what follows doesn't wait", Speedups[speedup].name);
				}
				if (frame + 1 < Settle || !waits || !NetworkPort::Progress().total)
					frame++;
				break;
			}
			if (block >= Warm)
			{
				open = &results[speedup][block - Warm];
				tags[number % std::size(tags)] = { number, open };
			}
			if (++frame < Settle + Measured)
				break;
			frame = 0;
			percent = 10 + 65 * (speedup * (Warm + Blocks) + ++block) / (Count * (Warm + Blocks));
			// The one before, once its last GPU times came in: the game may not get to the end
			if (block == Warm)
				for (uint32_t before = speedup; before--;)
					if (WasMeasured(before))
					{
						Log::Info("Measure: so far, {}", Row(before, PerFrame()));
						break;
					}
			if (block < Warm + Blocks)
				break;
			block = 0;
			speedup++;
			SkipUnoffered();
			if (speedup == Count)
				Next(Phase::SecondShot, now);
			restore = true;
			break;
		}

		case Phase::Profile:
			if (now - since >= ProfileTime)
				return End(true);
			break;
		}
	}

	// The GPU time of one evaluation of a real frame
	void Add(uint64_t number, float ms)
	{
		if (const auto& [tagged, to] = tags[number % std::size(tags)]; to && tagged == number)
			to->gpu += ms, to->evaluations++;
	}
} measure;
