#pragma once

#include <algorithm>
#include <cstdint>

// How often the U-Net's deep layers may be reused at the game's frame rate. What they keep belongs to the picture of the real frame it was
// made in: the older it is, the further the edges of what moves are from it, and when a full run puts them right again they flicker. So
// N counts only as far as what is kept doesn't get older than a limit. It never goes below 2, which reuses what the frame before made
struct ReuseAge
{
	static constexpr uint32_t Most = 6, Least = 2;
	static constexpr double PauseMs = 250.0; // a longer time between two real frames isn't their rate

	double last = -1.0, interval = 0.0; // of real frames, in ms, averaged
	uint32_t frames = 0;                // that the average has seen
	uint32_t steps = Most;              // the largest N

	// A real frame at now, in ms. limit: the age in ms, 0 for none
	void Frame(double now, double limit)
	{
		const double since = last < 0.0 ? 0.0 : now - last;
		last = now;
		if (since <= 0.0)
			return;
		if (since > PauseMs)
		{
			frames = 0;
			return;
		}
		// The first ones count more, so that it's right soon
		constexpr uint32_t Average = 64, Enough = 8;
		frames = (std::min)(frames + 1, Average);
		interval += (since - interval) / frames;
		if (limit <= 0.0)
			steps = Most;
		else if (frames >= Enough)
		{
			const auto fits = [limit](double ms) { return uint32_t(std::clamp(1.0 + limit / ms, double(Least), double(Most))); };
			// Up again only with some room, or a rate next to a limit would change it all the time
			constexpr double Room = 1.1;
			const uint32_t now = fits(interval);
			steps = now < steps ? now : (std::max)(steps, fits(interval * Room));
		}
	}
};
