// g++ -std=c++20 experiments/check_hudless.cpp -o check_hudless && ./check_hudless
// Synthetic cumulative GPU counters. No game, device, image or shader timings.
#include "../src/TunedMap.h"
#include <array>
#include <cassert>
#include <cstdio>

struct Input
{
    uint32_t moved, different, previous = 0, along = 0;
};

constexpr Input hud{ 10000, 100 }, late{ 10000, 8600, 5934 }, menu{ 10000, 10000 }, same{ 10000, 0 };
constexpr Input missing{ 10000, 1000, 0, 8000 }, idle{};

struct Session
{
    using Counts = std::array<uint32_t, TunedMap::BareWatch::Counts>;
    TunedMap::BareWatch watch;
    Counts gpu{};
    uint64_t pair = 1ull << 32;
    unsigned generated = 1;
    bool nvngx = true;
    bool sample() const { return watch.look || watch.use; }

    void step(Input input, bool matched = false)
    {
        ++pair;
        watch.Pair(gpu.data(), 14400, matched, nvngx, pair);
        const bool valid = watch.known, inspect = sample();
        if (inspect)
        {
            gpu[0] += input.different;
            gpu[1]++;
            gpu[2] += input.moved;
            gpu[3] += input.along;
            gpu[10] += input.previous;
        }
        // Even an immediately completed GPU copy must not affect this pair's other frames.
        for (unsigned i = 1; i < generated; i++)
        {
            assert(!watch.Pair(gpu.data(), 14400, matched, nvngx, pair));
            assert(watch.known == valid && sample() == inspect);
        }
        assert(!watch.known || watch.use);
    }

    unsigned recover(unsigned limit)
    {
        unsigned n = 0;
        while (!watch.known && n < limit)
            step(hud), ++n;
        assert(watch.known);
        return n;
    }
};

int main()
{
    for (unsigned generated : { 1u, 2u, 3u, 5u })
    {
        Session s;
        s.generated = generated;
        for (unsigned i = 0; i < 9; i++)
            s.step(late);
        assert(s.watch.share == 86 && s.watch.late == 69 && s.watch.refused);
        assert(!s.watch.use && !s.watch.known && s.watch.look);
        for (unsigned i = 0; i < 16; i++)
        {
            s.step(menu);
            assert(!s.watch.known);
        }
        unsigned afterMenu = s.recover(75);
        // A single bad observation window must not poison the next good pair.
        for (unsigned i = 0; i < 8; i++) s.step(late);
        assert(s.watch.known);
        for (unsigned i = 0; i < 16; i++) s.step(late);
        assert(!s.watch.known);
        unsigned afterLate = s.recover(75);
        int skipped = 0, longest = 0;
        for (unsigned i = 0; i < 4000; i++)
        {
            s.step(late);
            skipped = s.sample() ? 0 : skipped + 1;
            longest = (std::max)(longest, skipped);
            if (i >= 32) assert(!s.watch.known);
        }
        assert(longest == 31);
        unsigned afterPersistent = s.recover(82);
        std::printf("%ux: after menu %u, late %u, prolonged mismatch %u real pairs. Longest skipped run %d.\n",
            generated + 1, afterMenu, afterLate, afterPersistent, longest);

        // A new scene, even with the same counters and an old full frame of evidence.
        s.pair += TunedMap::PairsRemembered;
        s.step(idle);
        assert(!s.watch.known && s.sample());
        for (unsigned i = 0; i < 80; i++) s.step(idle);
        assert(!s.watch.known);
        s.recover(42);

        // The cut itself is told once, and it isn't taken for a look at the image.
        s.pair += TunedMap::PairsRemembered + 1;
        assert(s.watch.Pair(s.gpu.data(), 14400, false, true, s.pair) && s.watch.again && !s.watch.known && !s.watch.refused);
        s.step(idle);
        assert(!s.watch.again);
        s.recover(75);

        // A genuinely missing piece of the scene is still a hard veto.
        for (unsigned i = 0; i < 100; i++) s.step(missing);
        assert(s.watch.lacks && !s.watch.known && !s.sample());
        for (unsigned i = 0; i < 100; i++) s.step(hud);
        assert(!s.watch.known && !s.sample());
        s.pair = 2ull << 32;
        s.step(hud);
        assert(!s.watch.known && !s.watch.lacks && s.sample());
        s.recover(50);

        Session neutral;
        neutral.generated = generated;
        for (unsigned i = 0; i < 120; i++) neutral.step(same);
        assert(neutral.watch.same && !neutral.watch.known);
        neutral.recover(20);
        for (unsigned i = 0; i < 200; i++) neutral.step(menu, true);
        assert(!neutral.watch.known);
        neutral.recover(82);
    }
    // Single pairs with another frame's image, once it's known: it stays, and the log has them
    Session flips;
    flips.recover(75);
    flips.watch.pairsSeen = flips.watch.pairsOff = flips.watch.timesOff = 0;
    for (int i = 0; i < 120; i++) flips.step(i % 12 == 5 ? late : hud);
    assert(flips.watch.known && flips.watch.pairsSeen == 120 && flips.watch.pairsOff == 10 && flips.watch.timesOff == 10);
    // HUDFix and Streamline still follow their original cooldown.
    Session other;
    other.nvngx = false;
    for (int i = 0; i < 9; i++) other.step(late);
    for (int i = 0; i < 31; i++) { assert(!other.sample()); other.step(hud); }
    assert(other.watch.look);
    std::puts("PASS");
}
