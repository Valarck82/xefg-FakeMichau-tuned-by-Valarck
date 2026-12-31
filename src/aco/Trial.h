// Bounded selection between equivalent implementations of the same group of dispatches.
// Runs on the recording thread. No GPU wait, extra dispatch, or persistent driver-specific choice.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <utility>

namespace Aco22
{
    class Trial
    {
    public:
        static constexpr unsigned Minimum = 17;
        static constexpr unsigned Series = 5; // at most, while the times contradict each other
    private:
        static constexpr unsigned Warmup = 4, Rounds = 25;
        using Row = std::array<float, 3>;
        std::array<Row, Rounds> times{};
        std::array<unsigned char, (Warmup + Rounds) * 3> places{};
        unsigned generation = 0, issued = 0, variants = 0;
        unsigned width = 0, height = 0;
        bool leaning = false; // the last series was for another variant than the regular one
        uint64_t workload = 0; // Nonzero for RADV and the native U-Net. The native flow nets retain their original policy.
        // In every adjacent pair of rounds, each variant sees both early and late positions.
        unsigned Candidate(unsigned n) const
        {
            const unsigned round = n / variants, pos = n % variants;
            return (round / 2 + (round % 2 ? variants - 1 - pos : pos)) % variants;
        }

        bool Complete(unsigned round) const
        {
            const auto& row = times[round];
            return row[0] && row[1] && (variants == 2 || row[2]);
        }

        struct Sample { unsigned n; float ms; };
        // A variant's times at one place, in the order they were issued
        unsigned Collect(unsigned variant, unsigned place, std::array<Sample, Rounds>& out) const
        {
            unsigned count = 0;
            for (unsigned n = Warmup * variants; n < (Warmup + Rounds) * variants; ++n)
                if (const unsigned round = n / variants - Warmup; Candidate(n) == variant && places[n] == place && Complete(round))
                    out[count++] = { n, times[round][variant] };
            return count;
        }

        struct Comparison { float ratio = 1.0f; bool consistent = false; };
        // Variant i against j. The generated frames of a pair don't take the same time (the first follows the flow nets,
        // others the game's own work), and with as many of them as variants each round has every variant on another one.
        // So a time is only held against one of the same place in the pair, the nearest that isn't taken yet.
        Comparison Compare(unsigned i, unsigned j) const
        {
            std::array<float, Rounds> ratios{};
            unsigned count = 0, wins = 0;
            for (unsigned place = 0; place < Places; ++place)
            {
                std::array<Sample, Rounds> a{}, b{};
                const unsigned na = Collect(i, place, a);
                unsigned nb = Collect(j, place, b);
                for (unsigned x = 0; x < na && nb; ++x)
                {
                    unsigned best = 0;
                    for (unsigned y = 1; y < nb; ++y)
                        if (std::abs(int(b[y].n) - int(a[x].n)) < std::abs(int(b[best].n) - int(a[x].n)))
                            best = y;
                    wins += a[x].ms < b[best].ms;
                    ratios[count++] = a[x].ms / b[best].ms;
                    std::copy(b.begin() + best + 1, b.begin() + nb, b.begin() + best);
                    --nb;
                }
            }
            if (count < Rounds / 2)
                return {};
            std::sort(ratios.begin(), ratios.begin() + count);
            return { ratios[count / 2], wins * 5 >= 3 * count };
        }

        unsigned Start() const { return workload ? 0u : 1u; }

        // Another series. Results of the ones before are told apart by the generation
        void Again()
        {
            ++generation;
            issued = 0;
            times = {};
            done = false;
        }

        static constexpr float Less = 0.985f;
        bool Lower(unsigned i) const { return median[i] < median[selected] * Less; }

        void Decide()
        {
            done = true;
            std::array<float, Rounds> values{};
            for (unsigned i = 0; i < variants; ++i)
            {
                unsigned n = 0;
                for (unsigned round = 0; round < Rounds; ++round)
                    if (Complete(round))
                        values[n++] = times[round][i];
                pairs = n;
                if (n < Minimum)
                    return;
                std::sort(values.begin(), values.begin() + n);
                median[i] = values[n / 2];
            }
            // RADV and the native U-Net start on the regular path. The native flow nets start on variant 1
            // and test 2, then 0. Another variant takes a lower median and consistent wins at the same places.
            // Where only some of that is so, the times say nothing yet: another series decides, the last one
            // without the wins.
            // The regular path is variant 0. Anything else is only taken when two series in a row say that it's
            // faster: while something else has the GPU, a whole series can come out wrong (an RX 9070's U-Net: DXIL
            // 531 us once, 273 to 372 in all the others, and ACO's 375 was taken for faster)
            bool unclear = false, leans = false;
            const auto order = workload ? std::array<unsigned, 3>{ 1, 2, 0 } : std::array<unsigned, 3>{ 2, 0, 1 };
            for (unsigned i : order)
            {
                if (i >= variants || i == selected)
                    continue;
                const auto c = Compare(i, selected);
                if (Lower(i) && c.ratio < Less && (c.consistent || series >= Series))
                    selected = i;
                leans |= i && !selected && Lower(i) && c.ratio < Less;
            }
            // Only against what was taken in the end: what one of them left open with the one before doesn't matter any more
            for (unsigned i = 0; i < variants; ++i)
                unclear |= i != selected && (Lower(i) || Compare(i, selected).ratio < Less);
            const bool before = std::exchange(leaning, selected || leans);
            const bool first = selected && !before;
            confirming = 0;
            if ((unclear || first) && series < Series)
            {
                if (!unclear)
                    confirming = selected;
                selected = selected && first ? Start() : selected;
                ++series;
                Again();
            }
            else if (first)
                selected = 0;
        }

    public:
        static constexpr unsigned Places = 8;
        unsigned selected = 1, pairs = 0;
        unsigned series = 1; // the one that is being measured
        unsigned confirming = 0; // what the last series was won by, clearly, while another one has to say so too
        bool done = false;
        Row median{};

        // Whether it's another workload, which is measured from the start
        bool Configure(unsigned w, unsigned h, unsigned count, uint64_t key = 0)
        {
            if (width == w && height == h && variants == count && workload == key)
                return false;
            width = w;
            height = h;
            variants = count;
            workload = key;
            Restart();
            return true;
        }

        // Forgets what was measured, of this workload
        void Restart()
        {
            Again();
            selected = Start();
            leaning = false;
            confirming = 0;
            pairs = 0;
            series = 1;
            median = {};
        }

        bool Settled(unsigned w, unsigned h) const
        {
            return done && width == w && height == h;
        }

        bool Settled(unsigned w, unsigned h, uint64_t key) const { return Settled(w, h) && workload == key; }

        // place: the generated frame's in its pair
        unsigned Next(uint64_t& tag, unsigned place = 0)
        {
            tag = 0;
            if (done || !variants)
                return selected;
            const unsigned index = issued++;
            tag = (uint64_t(generation) << 32) | index;
            if (index >= (Warmup + Rounds) * variants)
                return selected;
            places[index] = static_cast<unsigned char>(std::min(place, Places - 1));
            return Candidate(index);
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
                {
                    Decide();
                    return;
                }
            }
            // Cap even a completely unavailable or interrupted readback.
            if (issued >= end + 64)
                Decide();
        }
    };
}
