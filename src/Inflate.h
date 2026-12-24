// Decoder of raw deflate streams (RFC 1951), for the shaders in Intel's igxess_fg.dll (XeFGModel16Shaders)
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <span>

namespace Inflate
{
	constexpr size_t MaxBits = 15;

	// Canonical Huffman codes: how many there are of each length, and the symbols in the codes' order
	struct Codes
	{
		std::array<uint16_t, MaxBits + 1> counts{};
		std::array<uint16_t, 288> symbols{};

		// lengths: each symbol's, 0 for none. False when they are no code. An incomplete one is only allowed as a single
		// code of one bit, or none at all, as zlib takes it
		bool Build(std::span<const uint8_t> lengths)
		{
			counts = {};
			for (uint8_t length : lengths)
				counts[length]++;

			int left = 1;
			for (size_t bits = 1; bits <= MaxBits; bits++)
			{
				left = left * 2 - counts[bits];
				if (left < 0)
					return false;
			}

			const size_t used = lengths.size() - counts[0];
			if (left > 0 && used > 0 && (used != 1 || counts[1] != 1))
				return false;

			std::array<uint16_t, MaxBits + 2> next{};
			for (size_t bits = 1; bits <= MaxBits; bits++)
				next[bits + 1] = next[bits] + counts[bits];

			for (size_t symbol = 0; symbol < lengths.size(); symbol++)
			{
				if (lengths[symbol])
					symbols[next[lengths[symbol]]++] = static_cast<uint16_t>(symbol);
			}

			return true;
		}
	};

	class Decoder
	{
	public:
		Decoder(std::span<const uint8_t> input, std::span<uint8_t> output) : input(input), output(output) {}

		// True when the stream ends properly and filled the output, no more and no less. What follows it isn't looked at
		bool Run()
		{
			bool last = false;

			while (!last && !failed)
			{
				last = Bits(1) != 0;

				switch (Bits(2))
				{
				case 0:
					Stored();
					break;
				case 1:
					Fixed();
					break;
				case 2:
					Dynamic();
					break;
				default:
					failed = true;
				}
			}

			return !failed && written == output.size();
		}

	private:
		std::span<const uint8_t> input;
		std::span<uint8_t> output;
		size_t read = 0;
		size_t written = 0;
		uint32_t buffer = 0; // bits of the last byte read that are left
		uint32_t buffered = 0;
		bool failed = false; // everything returns 0 from then on
		Codes literals, distances;

		uint32_t Bits(uint32_t count)
		{
			while (buffered < count)
			{
				if (failed || read == input.size())
				{
					failed = true;
					return 0;
				}

				buffer |= uint32_t(input[read++]) << buffered;
				buffered += 8;
			}

			const uint32_t value = buffer & ((1u << count) - 1);
			buffer >>= count;
			buffered -= count;
			return value;
		}

		uint32_t Symbol(const Codes& codes)
		{
			int code = 0, first = 0, index = 0;

			for (size_t bits = 1; bits <= MaxBits && !failed; bits++)
			{
				code |= static_cast<int>(Bits(1));
				const int count = codes.counts[bits];

				if (code - count < first)
					return codes.symbols[index + (code - first)];

				index += count;
				first = (first + count) * 2;
				code *= 2;
			}

			failed = true;
			return 0;
		}

		void Stored()
		{
			buffer = buffered = 0;
			const uint32_t size = Bits(16);

			if (Bits(16) != (size ^ 0xFFFF) || size > input.size() - read || size > output.size() - written)
				failed = true;

			for (uint32_t i = 0; i < size && !failed; i++)
				output[written++] = input[read++];
		}

		void Fixed()
		{
			std::array<uint8_t, 288> lengths;
			for (size_t i = 0; i < lengths.size(); i++)
				lengths[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
			literals.Build(lengths);

			std::array<uint8_t, 32> five;
			five.fill(5);
			distances.Build(five);
			Compressed();
		}

		void Dynamic()
		{
			constexpr uint8_t Order[] = { 16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15 };
			const uint32_t literalCount = Bits(5) + 257, distanceCount = Bits(5) + 1, orderCount = Bits(4) + 4;
			std::array<uint8_t, 286 + 30> lengths{};

			if (literalCount > 286 || distanceCount > 30)
				failed = true;

			for (uint32_t i = 0; i < orderCount; i++)
				lengths[Order[i]] = static_cast<uint8_t>(Bits(3));

			// This code has to be complete
			Codes& codes = literals;
			if (failed || !codes.Build(std::span(lengths).first(19)) || codes.counts[0] >= 18)
			{
				failed = true;
				return;
			}

			lengths = {};
			const uint32_t total = literalCount + distanceCount;

			for (uint32_t i = 0; i < total && !failed;)
			{
				const uint32_t symbol = Symbol(codes);

				if (symbol < 16)
				{
					lengths[i++] = static_cast<uint8_t>(symbol);
					continue;
				}

				const uint8_t repeated = symbol == 16 && i > 0 ? lengths[i - 1] : 0;
				const uint32_t times = symbol == 16 ? 3 + Bits(2) : symbol == 17 ? 3 + Bits(3) : 11 + Bits(7);

				if ((symbol == 16 && i == 0) || times > total - i)
				{
					failed = true;
					return;
				}

				for (uint32_t k = 0; k < times; k++)
					lengths[i++] = repeated;
			}

			// 256 ends the block
			if (failed || lengths[256] == 0 || !literals.Build(std::span(lengths).first(literalCount)) ||
				!distances.Build(std::span(lengths).subspan(literalCount, distanceCount)))
			{
				failed = true;
				return;
			}

			Compressed();
		}

		void Compressed()
		{
			constexpr uint16_t LengthBase[] = { 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83,
				99, 115, 131, 163, 195, 227, 258 };
			constexpr uint8_t LengthBits[] = { 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0 };
			constexpr uint16_t DistanceBase[] = { 1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769,
				1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577 };
			constexpr uint8_t DistanceBits[] = { 0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11,
				12, 12, 13, 13 };

			while (true)
			{
				uint32_t symbol = Symbol(literals);
				if (failed || symbol == 256)
					return;

				if (symbol < 256)
				{
					if (written == output.size())
						failed = true;
					else
						output[written++] = static_cast<uint8_t>(symbol);
					continue;
				}

				symbol -= 257;
				if (symbol >= std::size(LengthBase))
				{
					failed = true;
					return;
				}

				const size_t length = LengthBase[symbol] + Bits(LengthBits[symbol]);
				const uint32_t slot = Symbol(distances);

				if (failed || slot >= std::size(DistanceBase))
				{
					failed = true;
					return;
				}

				const size_t distance = DistanceBase[slot] + Bits(DistanceBits[slot]);

				if (failed || distance > written || length > output.size() - written)
				{
					failed = true;
					return;
				}

				// Byte by byte, it can repeat what it writes
				for (size_t i = 0; i < length; i++, written++)
					output[written] = output[written - distance];
			}
		}
	};
} // namespace Inflate
