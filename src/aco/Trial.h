// Bounded selection between equivalent implementations of the same group of dispatches.
// Runs on the recording thread. No GPU wait, extra dispatch, or persistent driver-specific choice.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>

namespace Aco22
{
    class Trial
    {
    public:
        static constexpr unsigned Minimum = 17;
    private:
        static constexpr unsigned Warmup = 4, Rounds = 25;
        using Row = std::array<float, 3>;
        std::array<Row, Rounds> times{};
        unsigned generation = 0, issued = 0, variants = 0;
        unsigned width = 0, height = 0;
        uint64_t workload = 0; // Nonzero for RADV and the native U-Net. The native flow nets retain their original policy.
        // In every adjacent pair of rounds, each variant sees both early and late positions.
        unsigned Candidate(unsigned n) const
        {
            const unsigned round = n / variants, pos = n % variants;
            return (round / 2 + (round % 2 ? variants - 1 - pos : pos)) % variants;
        }

        void Decide()
        {
            done = true;
            std::array<float, Rounds> values{};
            for (unsigned i = 0; i < variants; ++i)
            {
                unsigned n = 0;
                for (const auto& row : times)
                    if (row[0] && row[1] && (variants == 2 || row[2]))
                        values[n++] = row[i];
                pairs = n;
                if (n < Minimum)
                    return;
                std::sort(values.begin(), values.begin() + n);
                median[i] = values[n / 2];
            }
            // RADV and the native U-Net start on the regular path. Require both a lower median and
            // consistent paired wins. The native flow nets still start on variant 1 and test 2, then 0.
            const unsigned first = workload ? 1u : 2u;
            const unsigned second = workload ? 2u : 0u;
            for (unsigned i : { first, second })
            {
                if (i >= variants || median[i] >= median[selected] * 0.985f)
                    continue;
                unsigned wins = 0;
                for (const auto& row : times)
                    if (row[0] && row[1] && (variants == 2 || row[2]) && row[i] < row[selected])
                        ++wins;
                if (wins * 5 >= 3 * pairs)
                    selected = i;
            }
        }

    public:
        unsigned selected = 1, pairs = 0;
        bool done = false;
        Row median{};

        void Configure(unsigned w, unsigned h, unsigned count, uint64_t key = 0)
        {
            if (width == w && height == h && variants == count && workload == key)
                return;
            const unsigned next = generation + 1;
            *this = {};
            generation = next;
            width = w;
            height = h;
            variants = count;
            workload = key;
            selected = key ? 0u : 1u;
        }

        bool Settled(unsigned w, unsigned h) const
        {
            return done && width == w && height == h;
        }

        bool Settled(unsigned w, unsigned h, uint64_t key) const { return Settled(w, h) && workload == key; }

        unsigned Next(uint64_t& tag)
        {
            tag = 0;
            if (done || !variants)
                return selected;
            const unsigned index = issued++;
            tag = (uint64_t(generation) << 32) | index;
            return index < (Warmup + Rounds) * variants ? Candidate(index) : selected;
        }

        void Read(uint64_t tag, float ms)
        {
            if (done || !variants)
                return;
            // The readback ring can still contain another resolution's samples.
            const unsigned n = unsigned(tag);
            const unsigned end = (Warmup + Rounds) * variants;
            if (unsigned(tag >> 32) == generation && n < end && n < issued)
            {
                if (n >= Warmup * variants && ms > 0.0f && ms < 1000.0f)
                    times[n / variants - Warmup][Candidate(n)] = ms;
                if (n == end - 1)
                    Decide();
            }
            // Cap even a completely unavailable or interrupted readback.
            if (!done && issued >= end + 64)
                Decide();
        }
    };
}
