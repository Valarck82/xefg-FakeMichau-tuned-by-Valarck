// What the kernels by the motion map (shaders/tuned/TunedMotionMap.comp and the ones that read it) take of XeFG's root constants: w, the 51 of
// its warp. For the Vulkan path (TunedOptical.inl, TunedWarp.inl) and the native D3D12 one (TunedNative.inl)
#pragma once
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>

namespace TunedMap
{
	// Groups of size that cover n, or the texels of an image with one for every size pixels
	constexpr uint32_t Groups(uint32_t n, uint32_t size) { return (n + size - 1) / size; }

	// Whether Cleaner UI goes on from what it learnt with a pair of real frames: the last one, or one of the few before it, if the ones in
	// between weren't interpolated, or not by the dll's kernels. What it learnt goes by the pixel of the screen. 0: none
	constexpr uint32_t PairsRemembered = 8;
	constexpr bool Remembered(uint64_t before, uint64_t now) { return before && now > before && now - before <= PairsRemembered; }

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
