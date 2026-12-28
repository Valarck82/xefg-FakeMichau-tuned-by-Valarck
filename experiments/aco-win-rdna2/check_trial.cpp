// g++ -std=c++20 experiments/aco-win-rdna2/check_trial.cpp -o check_trial
#include "../../src/aco/Trial.h"
#include <array>
#include <cassert>
#include <cstdio>

using Aco22::Trial;

struct Pending
{
    uint64_t tag = 0;
    float ms = 0;
};

unsigned Simulate(unsigned count, std::array<float, 3> times, bool missing = false, uint64_t workload = 0)
{
    Trial trial;
    Pending ring[32]{};
    unsigned issued[3]{};
    for (unsigned i = 0; i < 160; ++i)
    {
        trial.Configure(160, 90, count, workload);
        uint64_t tag;
        unsigned v = trial.Next(tag);
        assert(v < count && tag);
        auto& prev = ring[i % 32];
        trial.Read(prev.tag, prev.ms);
        // Ignore warmup, missing command lists, and a few very expensive frames.
        float ms = times[v] * (((i + 2) % 17 == 0 || i < count * 4) ? 8.0f : 1.0f);
        prev = { tag, missing || i % 41 == 0 ? 0.0f : ms };
        if (i < 29 * count)
            ++issued[v];
        if (trial.done)
        {
            for (unsigned j = 0; j < count; ++j)
                assert(issued[j] == 29);
            assert(trial.Next(tag) == trial.selected && !tag);
            if (!missing)
                assert(trial.pairs >= 20);
            return trial.selected;
        }
    }
    assert(false);
    return 99;
}

// Three generated frames per pair, each with its own time: what an RX 6700M's U-Net measured at 4X, where the choice stayed
// on DXIL. from, to: calls whose times are turned around, as when something else takes the GPU
unsigned Places(std::array<float, 3> times, std::array<float, 3> places, unsigned& series, unsigned from = 0, unsigned to = 0)
{
    Trial trial;
    trial.Configure(1280, 720, 3, 5);
    Pending ring[32]{};
    for (unsigned i = 0; i < 1000 && !trial.done; ++i)
    {
        uint64_t tag;
        const unsigned v = trial.Next(tag, i % 3);
        auto& prev = ring[i % 32];
        trial.Read(prev.tag, prev.ms);
        prev = { tag, times[i >= from && i < to ? 2 - v : v] * places[i % 3] };
    }
    assert(trial.done);
    series = trial.series;
    return trial.selected;
}

int main()
{
    unsigned series;
    assert(Places({1.384f, 1.161f, 1.295f}, {1.0f, 1.0f, 1.0f}, series) == 1 && series == 1);
    assert(Places({1.384f, 1.161f, 1.295f}, {1.0f, 1.5f, 1.2f}, series) == 1 && series == 1);
    assert(Places({1.384f, 1.161f, 1.295f}, {1.0f, 2.0f, 3.0f}, series) == 1 && series == 1);
    assert(Places({1.0f, 1.05f, 1.04f}, {1.0f, 2.0f, 3.0f}, series) == 0);
    // Half of a series says the opposite: it isn't settled with that one
    assert(Places({1.0f, 0.8f, 1.2f}, {1.0f, 1.0f, 1.0f}, series, 12, 52) == 1);
    {
        Trial again;
        again.Configure(1280, 720, 2, 5);
        uint64_t tag = 0, first = 0;
        // Lower in the middle, but only every other time
        for (unsigned i = 0; i < 58; ++i)
        {
            const auto v = again.Next(tag);
            if (!i)
                first = tag;
            again.Read(tag, v ? (i / 2 % 2 ? 1.2f : 0.9f) : (i / 2 % 2 ? 0.95f : 1.2f));
        }
        assert(!again.done && again.series == 2 && again.selected == 0);
        assert(!again.Settled(1280, 720, 5));
        again.Read(first, 0.1f); // of the series before
        for (unsigned i = 0; i < 58; ++i)
        {
            const auto v = again.Next(tag);
            again.Read(tag, v ? 0.8f : 1.0f);
        }
        assert(again.done && again.selected == 1);
        again.Restart();
        assert(!again.done && again.selected == 0 && again.series == 1 && !again.Configure(1280, 720, 2, 5));
    }
    {
        // The first one leaves it open against the regular path, but the second one beats both: that's settled
        Trial open;
        open.Configure(1280, 720, 3, 5);
        uint64_t tag = 0;
        for (unsigned i = 0; i < 87; ++i)
        {
            const auto v = open.Next(tag);
            const bool odd = i / 3 % 2;
            open.Read(tag, v == 2 ? 0.5f : v ? (odd ? 1.2f : 0.9f) : (odd ? 0.95f : 1.2f));
        }
        assert(open.done && open.series == 1 && open.selected == 2);
    }
    assert(Simulate(2, {0.7f, 0.9f, 0.0f}) == 0);
    assert(Simulate(2, {0.9f, 0.7f, 0.0f}) == 1);
    assert(Simulate(3, {0.5f, 0.8f, 0.6f}) == 0);
    assert(Simulate(3, {0.8f, 0.5f, 0.6f}) == 1);
    assert(Simulate(3, {0.7f, 0.8f, 0.5f}) == 2);
    assert(Simulate(3, {0.99f, 1.0f, 0.99f}) == 1);
    assert(Simulate(3, {0.4f, 1.0f, 0.5f}, true) == 1);
    // On RADV the regular path wins a tie or a missing timer. Each net decides independently.
    assert(Simulate(2, {0.9f, 0.7f}, false, 5) == 1);
    assert(Simulate(2, {0.7f, 0.9f}, false, 5) == 0);
    assert(Simulate(3, {1.0f, 0.99f, 0.99f}, false, 5) == 0);
    assert(Simulate(3, {1.0f, 0.8f, 0.7f}, false, 5) == 2);
    assert(Simulate(3, {1.0f, 0.7f, 0.8f}, false, 5) == 1);
    assert(Simulate(3, {1.0f, 0.7f, 0.8f}, true, 5) == 0);
    Trial mainNet, sideNet;
    mainNet.Configure(1280, 720, 3, 5);
    sideNet.Configure(640, 360, 2, 5);
    uint64_t previous = 0;
    for (int i = 0; i < 87; ++i)
    {
        auto v = mainNet.Next(previous);
        mainNet.Read(previous, v == 2 ? 0.75f : 1.0f);
    }
    assert(mainNet.done && mainNet.selected == 2 && !sideNet.done);
    mainNet.Configure(1280, 720, 3, 5);
    assert(mainNet.done && mainNet.selected == 2);
    assert(mainNet.Settled(1280, 720, 5) && !mainNet.Settled(1280, 720, 7) && !mainNet.Settled(1280, 721, 5));
    mainNet.Configure(1280, 720, 3, 7);
    mainNet.Read(previous, 0.2f);
    assert(!mainNet.done && mainNet.selected == 0 && !mainNet.pairs);
    Trial t;
    t.Configure(160, 90, 3);
    uint64_t old = 0;
    for (unsigned i = 0; i < 87; ++i)
        t.Next(old);
    t.Configure(161, 90, 3);
    t.Read(old, 0.01f);
    assert(!t.done && t.pairs == 0 && t.selected == 1);
    for (unsigned i = 0; i < 160; ++i)
    {
        uint64_t tag;
        t.Next(tag);
        t.Read(0, 0.0f);
    }
    assert(t.done && t.pairs == 0);
    t.Configure(161, 90, 2);
    assert(!t.done);
    std::puts("PASS ACO matched timings, fallback, outliers, timeout and stale samples");
}
