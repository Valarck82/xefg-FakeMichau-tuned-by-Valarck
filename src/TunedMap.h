// What the kernels by the motion map (shaders/tuned/TunedMotionMap.comp and the ones that read it) take of XeFG's root constants: w, the 51 of
// its warp. For the Vulkan path (TunedOptical.inl, TunedWarp.inl) and the native D3D12 one (TunedNative.inl)
#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <utility>

namespace TunedMap
{
	// Groups of size that cover n, or the texels of an image with one for every size pixels
	constexpr uint32_t Groups(uint32_t n, uint32_t size) { return (n + size - 1) / size; }

	// Whether Cleaner UI goes on from what it learnt with a pair of real frames: the last one, or one of the few before it, if the ones in
	// between weren't interpolated, or not by the dll's kernels. What it learnt goes by the pixel of the screen. 0: none
	constexpr uint32_t PairsRemembered = 8;
	constexpr bool Remembered(uint64_t before, uint64_t now) { return before && now > before && now - before <= PairsRemembered; }

	// Cleaner UI where the game gives an image without the interface: whether the image is that. It may be another frame's, or from before the
	// game's last effects, and then a good part of what moves differs from the shown one, or have the interface too, and then nothing does. By
	// what shaders/tuned/TunedHudBare.comp counts on the GPU, which gets here some frames later. While nothing moves any image looks right, so
	// nothing is decided until enough has, and until then nothing goes by the image. One that isn't of use is looked at again now and then.
	// And it may lack a part of the scene, as what is brightest: shaders/tuned/TunedHudTiles.comp counts what goes along with the scene, which most of
	// the interface doesn't. Prompts, names and other markers do, so some of that is fine. It isn't seen in every scene, so such an image isn't
	// tried again until a new NVNGX scene or a new set of images
	// One whose colors were changed afterwards, as ReShade does, differs in all of it. FrameGenerator learns the change then and gives the image
	// with it (TunedColors.h), which is looked at from the start and isn't used until it's known to be right
	class BareWatch
	{
	public:
		bool use = true, look = false; // the pair goes by the image once it's known, or it doesn't and its image is to be looked at
		bool known = false;            // that it's of use, seen while something moved
		uint32_t share = 0;            // of what moves that differs, in %
		uint32_t late = 0, early = 0;  // of what differs, what is as in the frame before, and as in the one after, in %
		bool lacks = false;            // a part of the scene, and it isn't tried again
		uint32_t with = 0;             // of what moves, how much more differs and goes along with the scene than doesn't, in %
		bool matched = false;          // the image has the shown one's colors, as they were learnt
		bool differs = false;          // most of it, and not as another frame would: its colors may be other ones, or it's of another screen
		bool refused = false;          // looked at just now, and it isn't of use
		bool same = false;             // as the frame, and nothing goes by it until it isn't: there's no interface now, or the image has it too

		bool again = false;            // the scene was cut just now: what was known of the one before is gone, and nothing is of this one yet

		// For the log, while it's known to be of use: the pairs seen, the ones whose image was another frame's all the same, where the shaders
		// clean nothing (TunedHudTiles.comp), and how many times that started. Whoever logs them sets them back
		uint32_t pairsSeen = 0, pairsOff = 0, timesOff = 0;

		static constexpr uint32_t Counts = 13; // that the GPU gives, the last one for itself
		// What the lists' buffer has from there on, with what only the GPU reads: a word more, nine for each tile, another one, one for each
		// square of 4 x 4 tiles, another one for each tile, two, and TunedCleanFrame.comp's seven: CleanWatch's Counts (shaders/tuned/TunedHudLists.glsl)
		static constexpr uint64_t Bytes(uint32_t tilesX, uint32_t tilesY)
		{
			return (Counts + 2 + uint64_t(tilesX) * tilesY * 10 + uint64_t((tilesX + 3) / 4) * ((tilesY + 3) / 4) + 9) * 4;
		}

		// Once per pair of real frames with such an image. counts, since ever: tiles that move and differ there, pairs, tiles that move, and how
		// many more go along with the scene than the few that would be fine; and from the tenth, the ones of late and early. all: the tiles of
		// an image. match: matched, for this pair. only: that there's no other way when it isn't of use, so one that is as the frame isn't
		// refused, and the interface is seen as soon as there is any. True: use changed, or known, or same, or it's refused once more,
		// or again
		bool Pair(const volatile uint32_t* counts, uint32_t all, bool match, bool only, uint64_t pair)
		{
			// A 6x frame calls here five times. A retry advances once per real pair, even when
			// there was no GPU work to read back. Reset and a new XeFG context skip pair numbers.
			if (pair == watchedPair)
				return false;
			const bool cut = only && watchedPair && !Remembered(watchedPair, pair);
			const bool told = known || same || lacks || refused; // what the menu says of the scene before
			if (cut)
				*this = BareWatch{};
			watchedPair = pair;
			const uint32_t tiles = counts[0], pairs = counts[1], moved = counts[2], along = counts[3], lates = counts[10], earlies = counts[11];
			constexpr uint32_t Enough = 8, Old = 512, Long = 16, First = 32, Most = 1024, MostLooks = 64, Settled = 1024, Restarted = 4096, MostShare = 35, Calm = 4, Along = 9;
			const bool usedBefore = use, knownBefore = known, sameBefore = same;
			const uint32_t newer = pairs - rawPairs, off = tiles - rawTiles, movedNow = moved - rawMoved;
			if (known && newer && newer <= 4) // mostly one, as the GPU gets there
			{
				const bool was = std::exchange(wasOff, uint64_t(off) * 10 > uint64_t(movedNow) * 6); // BareFits in TunedHudLists.glsl
				pairsSeen += newer, pairsOff += wasOff ? newer : 0, timesOff += wasOff && !was;
			}
			rawPairs = pairs, rawTiles = tiles, rawMoved = moved;
			const auto start = [&] { lastPairs = pairs, lastTiles = tiles, lastMoved = moved, lastAlong = along, lastLates = lates, lastEarlies = earlies; };
			if (cut)
			{
				// Ignore old accumulated counts and let in-flight pairs drain. Keep checking,
				// but don't let the shader use the new scene before it qualifies on its own.
				start();
				matched = match;
				use = !match;
				look = match;
				settles = true;
				return again = told;
			}
			refused = again = false;
			if (match != matched)
			{
				matched = match, settles = match || use;
				if (settles || only) // not what it was before a pause
					left = 0;
				use = known = lacks = differs = same = false, bad = good = calm = 0, strays = 0;
			}
			if (!settles && !use && !look) // what comes now is from before it was looked at
				start();
			const uint32_t passed = pairs - lastPairs, found = tiles - lastTiles, moves = moved - lastMoved;
			// A whole screen of movement in all: a moment of the camera's
			const bool decides = passed >= Enough && moves >= all && passed < Restarted; // with more pairs, the counts are another buffer's
			if (settles) // the pairs on their way were with the other image
			{
				if (passed >= Enough)
					start(), settles = false;
			}
			else if (decides && !lacks)
			{
				// Each tile that goes along counts as nine that don't. A moment of it isn't enough to leave the image for good
				// In a matched image it's what the map is wrong about, so none of it is fine
				const int32_t much = int32_t(all / 16), goes = int32_t(along - lastAlong), fine = matched ? 0 : int32_t(moves / 4);
				strays = std::clamp(strays + std::clamp(goes > 0 ? (std::max)(goes - fine, 0) : goes, -much, much / 4), -much, much);
				const bool scene = strays >= much / 4 * 4;
				lacks = scene && !matched; // a matched one may only have colors that haven't been learnt
				with = uint32_t(uint64_t((std::max)(goes, 0)) * 100 / Along / moves);
				share = uint32_t(uint64_t(found) * 100 / moves);
				late = uint32_t(uint64_t(lates - lastLates) * 100 / (std::max)(found, 1u));
				early = uint32_t(uint64_t(earlies - lastEarlies) * 100 / (std::max)(found, 1u));
				const bool fits = share <= MostShare && (known || found) && !scene, still = moves < uint64_t(passed) * all / 10;
				differs = share > MostShare && late <= 50 && early <= 50;
				// Nothing alike: a loading screen or a menu, which says nothing of the image later on, or other colors. It isn't left out for long
				const bool another = share >= 90 && late <= 10 && early <= 10;
				same = only && !found && !known && !lacks;
				if (lacks)
					use = known = false, refused = true;
				else if (same) // and right in all that moved, which leaves little to find out
					use = true, bad = 0, calm = (std::max)(calm, Calm - 1);
				else if (fits) // without interface now is fine, once it has had some
				{
					// Where the scene doesn't go far, nothing tells: after a while, it's fine
					calm += strays <= 0;
					known = known || strays == -much || calm >= Calm;
					use = !matched || known, bad = 0;
					if ((good += passed) >= Settled) // one that comes and goes is tried less and less often
						wait = First;
				}
				else if (known && still)
					; // hardly anything but the interface moves: that doesn't make it a bad one
				else if (use)
				{
					bad += passed, use = known && bad < Long, known = use, calm = 0; // a flash may be a moment
					if (!use)
						left = wait, wait = another ? wait : (std::min)(wait * 2, Most), good = 0, refused = true;
				}
				else
					left = wait = another ? (std::max)(wait, (std::min)(wait * 2, MostLooks)) : (std::min)(wait * 2, Most), refused = true;
				if (!found && !use && !lacks) // it has the interface too, or there's none now: soon there may be
					left = wait = First;
			}
			if ((decides || passed >= Old) && !settles)
				start();
			// NVNGX has no fallback while its HUDless image is rejected. Look through a
			// transient mismatch without a blind pause. A persistently bad source costs
			// GPU time to probe, so space further attempts by 4, 8, 16 and at most 32 pairs.
			// This only schedules probes. BareKnown, BareFits and the missing-scene veto
			// still have to allow cleaning, as they did before.
			if (!only || known)
				retry = 0;
			else if (refused && !lacks)
			{
				left = retry;
				retry = retry ? (std::min)(2 * retry, First) : 4u;
			}
			look = !use && !lacks && (!left || !--left);
			return use != usedBefore || known != knownBefore || same != sameBefore || refused;
		}

	private:
		uint64_t watchedPair = 0;
		uint32_t retry = 0;
		uint32_t rawPairs = 0, rawTiles = 0, rawMoved = 0; // at the last call
		bool wasOff = false;
		uint32_t lastTiles = 0, lastPairs = 0, lastMoved = 0, lastAlong = 0, lastLates = 0, lastEarlies = 0, bad = 0, good = 0, wait = 32, left = 0, calm = 0;
		int32_t strays = 0;
		bool settles = false; // the image is another one since a moment ago
	};

	// The real frames as XeFG gets them with Cleaner UI where the game gives an image without interface: that image's scene, so that XeFG has no
	// interface to drag along (shaders/tuned/TunedCleanFrame.comp). Only while the game draws something in that image too that stays in its
	// place, as the lines of a scope (TunedHudDrawn.comp): nothing else takes those off, and without any it isn't worth what it takes. It looks
	// at each image on its own, and where one is another frame's it leaves the shown one, which BareWatch can't tell from one without interface.
	// If that goes on, XeFG gets the shown ones for a while, and BareWatch looks at the game's images as they are
	class CleanWatch
	{
	public:
		static constexpr uint32_t Counts = 9; // the last ones of the lists' buffer (shaders/tuned/TunedHudLists.glsl)

		// counts: those, which get here some frames later. In how many tiles the game draws something in both, for the last two pairs, and last
		// how many images weren't of their frame since ever. tiles: the ones of an image. The same for all of a pair
		bool Goes(const volatile uint32_t* counts, uint64_t pair, uint32_t tiles)
		{
			if (std::exchange(lastPair, pair) != pair)
			{
				const uint32_t first = counts[0], second = counts[1], off = counts[Counts - 1];
				if (uint64_t(first > second ? first : second) * 300 >= tiles) // as manyDrawn there
					drawnUntil = pair + After;
				run = off > lastOff && pair >= until ? run + (off - lastOff) : 0, lastOff = off;
			}
			if (run >= Long)
				Stop(pair);
			return pair >= until && pair < drawnUntil;
		}

		void Stop(uint64_t pair) { run = 0, until = pair + Rest; }

	private:
		static constexpr uint32_t Long = 16, Rest = 256, After = 32; // pairs
		uint64_t lastPair = 0, until = 0, drawnUntil = 0;
		uint32_t lastOff = 0, run = 0;
	};

	// Whether the warp of x X y groups is one the plugin's kernels can do. Any output size: in an odd one, the compositions by quads write
	// a row or a column more, which is outside the image: nowhere
	inline bool KnownWarp(const uint32_t* w, uint32_t x, uint32_t y)
	{
		const uint32_t width = w[38], height = w[39];
		return width && height && w[28] == (width + 1) / 2 && w[29] == (height + 1) / 2 && w[30] >= w[28] && w[31] >= w[29] &&
			x >= Groups(w[28], 8) && y >= Groups(w[29], 16) && w[36] && w[37] && w[46] >= w[36] && w[46] <= width && w[37] <= height;
	}

	// And whether it can go by the motion map. full: its motion vectors are of the output's size
	inline bool KnownMap(const uint32_t* w, bool full)
	{
		const uint32_t width = w[38], height = w[39];
		const auto value = [&](uint32_t i) { return std::bit_cast<float>(w[i]); };
		// The kernels leave the clamps to the two frames' edges to the sampler: they have to be whole textures
		const auto whole = [&](uint32_t rect, uint32_t inverse)
		{
			return !w[rect] && !w[rect + 1] && w[rect + 2] == width && w[rect + 3] == height &&
				std::abs(value(inverse) * width - 1.0f) < 0.0001f && std::abs(value(inverse + 1) * height - 1.0f) < 0.0001f;
		};
		// The map's border takes jitters of less than a cell. The last pixel has to be inside the motion vectors
		const bool jitter = full || (std::abs(value(22)) < 1.0f && std::abs(value(23)) < 1.0f);
		// With motion vectors of the output's size, a pixel's cell has to be itself
		const bool cells = !full || (w[12] == width && w[13] == height && w[16] == width && w[17] == height &&
			(w[49] || (std::abs(value(18) * w[12] - 1.0f) < 0.0001f && std::abs(value(19) * w[13] - 1.0f) < 0.0001f)));
		return w[12] && w[13] && w[12] <= width && w[13] <= height && w[16] && w[17] && w[8] == width && w[9] == height && jitter && cells &&
			value(10) > 0.0f && value(10) * width < 1.0001f && value(11) > 0.0f && value(11) * height < 1.0001f &&
			value(50) > 0.0f && value(50) < 1.0f && whole(0, 42) && whole(4, 44);
	}

	constexpr uint32_t WarpWords = 32, CompositionWords = 48;
	constexpr uint32_t AddedInterface = 4; // XeFG's composition mode with the game's image without interface, the only one of 2 to 5 that the dll asks for

	// TunedWarpMap.comp's push constants, so that the GPU doesn't work them out in every wave. Not the two divisions: the CPU rounds one a
	// bit away from the GPU sometimes, which already changes the network's input
	inline void WarpNumbers(const uint32_t* w, uint32_t* pc)
	{
		const auto number = [&](uint32_t i, float value) { pc[i] = std::bit_cast<uint32_t>(value); };
		std::copy_n(w + 28, 4, pc);        // rect
		std::copy_n(w + 42, 4, pc + 4);    // inverse
		number(8, float(w[38] - 1));       // flowStep
		number(9, float(w[39] - 1));
		pc[10] = w[47];
		pc[11] = w[50];
		pc[12] = w[36] - 1;                // flowLast
		pc[13] = w[37] - 1;
		pc[14] = w[46];
		pc[15] = 0;
		std::copy_n(w + 8, 4, pc + 16);    // size
		number(20, float(w[12]));          // cells
		number(21, float(w[13]));
		std::copy_n(w + 26, 2, pc + 22);
		std::copy_n(w + 20, 4, pc + 24);   // motionScale
		std::copy_n(w + 32, 2, pc + 28);   // motionOrigin
		std::copy_n(w + 12, 2, pc + 30);
	}

	// The same for the compositions with MAP, from pc[20] on. The first 18 are XeFG's composition's
	inline void CompositionNumbers(const uint32_t* w, uint32_t* pc)
	{
		const auto number = [&](uint32_t i, float value) { pc[i] = std::bit_cast<uint32_t>(value); };
		const float time = std::bit_cast<float>(w[50]);
		std::copy_n(w + 42, 4, pc + 20);                   // inverse
		number(24, float(w[36] - 1) / float(w[38] - 1));   // flowStep
		number(25, float(w[37] - 1) / float(w[39] - 1));
		pc[26] = w[47];
		number(27, time / (1.0f - time));
		pc[28] = w[36] - 1;                                // flowLast
		pc[29] = w[37] - 1;
		pc[30] = w[46];
		std::copy_n(w + 8, 4, pc + 32);                    // size
		number(36, float(w[12]));                          // cells
		number(37, float(w[13]));
		std::copy_n(w + 26, 2, pc + 38);
		std::copy_n(w + 20, 4, pc + 40);                   // motionScale
		std::copy_n(w + 32, 2, pc + 44);                   // motionOrigin
		std::copy_n(w + 12, 2, pc + 46);
	}
}
