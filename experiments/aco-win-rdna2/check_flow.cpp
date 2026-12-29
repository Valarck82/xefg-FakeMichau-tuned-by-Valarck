// C++20. Pass the generated flow directory to check the exact bytes before binding.
#include "../../src/aco/Flow.h"
#include "../../src/aco/UNet.h"
#include <array>
#include <cassert>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <vector>

// Only the address and the hashes' values change, not what the note says of their types
void Same(const Aco22::Binary& a, const Aco22::Binary& b)
{
    assert(a.size == b.size);
    for (unsigned at : { a.hash, a.api })
        assert(b.bytes[at - 2] == 0x92 && b.bytes[at - 1] == 0xCF && b.bytes[at + 8] == 0xCF);
    for (unsigned n = 0; n < a.size; n++)
    {
        const auto in = [n](unsigned at, unsigned bytes) { return n >= at && n < at + bytes; };
        assert(a.bytes[n] == b.bytes[n] || in(Aco22::Lo, 4) || in(Aco22::Hi, 4) || in(a.hash, 8) || in(a.hash + 9, 8) ||
            in(a.api, 8) || in(a.api + 9, 8));
    }
}

// A driver may find an object that it has by any of these, so none of them may be another object's
void Identity(const Aco22::Binary& o, std::array<std::set<uint64_t>, 6>& seen)
{
    uint64_t w[4];
    for (unsigned n = 0; n < 4; n++)
        std::memcpy(&w[n], o.bytes + (n < 2 ? o.hash : o.api) + n % 2 * 9, 8);
    const uint64_t ids[]{ w[0], w[1], w[2], w[3], w[0] ^ w[1], w[2] ^ w[3] };
    for (unsigned n = 0; n < 6; n++)
        assert(seen[n].insert(ids[n]).second);
}

int main(int argc, char** argv)
{
    using namespace Aco22;
    constexpr const unsigned char* legacy[]{ gfx1030, upload, gfx1032, gfx1033, gfx1034, gfx1035, gfx1036 };
    constexpr const char* names[]{ "TunedRefineConv", "AcoRefine", "AcoCoarseSmall", "AcoCoarseMedium", "AcoCoarseLarge" };
    constexpr unsigned threads[]{ 256, 64, 96, 96, 192 };
    constexpr unsigned widths[]{ 160, 160, 32, 40, 60 };
    constexpr unsigned heights[]{ 90, 90, 17, 23, 34 };
    constexpr unsigned x[]{ 225, 225, 17, 28, 32 };
    constexpr unsigned y[]{ 4, 4, 14, 29, 14 };
    // Of one chip at a time, as in a game: all five kernels, and the U-Net's below
    std::array<std::set<uint64_t>, 6> chips[7];
    for (unsigned i = 0; i < 5; i++)
    {
        const auto kind = Flow(i);
        const auto grid = DispatchGrid(kind, widths[i], heights[i]);
        assert(grid.x == x[i] && grid.y == y[i] && grid.threads == threads[i]);
        assert(grid.spatial == (i == 3 ? grid.y : grid.x));
        assert(!DispatchGrid(kind, 0, 1).spatial);
        assert(!DispatchGrid(kind, 65536, 65536).spatial);
        for (unsigned chip = 0; chip < 7; chip++)
        {
            auto& seen = chips[chip];
            Binary obj;
            assert(obj.Load(kind, legacy[chip]));
            assert(obj.bytes[48] == legacy[chip][48]);
            if (argc == 2)
            {
                std::ifstream input(std::string(argv[1]) + "/gfx103" + std::to_string(chip) + "/" + names[i] + "/kernel.elf", std::ios::binary);
                assert(input.good());
                std::vector<unsigned char> file(std::istreambuf_iterator<char>(input), {});
                assert(file.size() == obj.size && !std::memcmp(file.data(), obj.bytes, obj.size));
            }
            uint32_t lo, hi;
            std::memcpy(&lo, obj.bytes + Lo, 4);
            std::memcpy(&hi, obj.bytes + Hi, 4);
            assert(lo == 0x51a7c0de && hi == 0x4dadbeef);
            const Binary unbound = obj;
            constexpr uint64_t addr = 0x234512340000ull;
            obj.Bind(addr);
            std::memcpy(&lo, obj.bytes + Lo, 4);
            std::memcpy(&hi, obj.bytes + Hi, 4);
            assert((uint64_t(hi) << 32 | lo) == addr);
            Same(unbound, obj);
            Identity(obj, seen);
            // The tables of six layers next to each other, as the driver places them
            for (unsigned layer = 1; layer < 6; layer++)
            {
                Binary next = unbound;
                next.Bind(addr + layer * 0x10000ull);
                Same(unbound, next);
                Identity(next, seen);
            }
        }
    }
    for (unsigned chip = 0; chip < 7; chip++)
        for (const auto& kernel : UNetObjects)
            for (unsigned table = 0; table < 6; table++)
            {
                Binary obj;
                assert(obj.Load(kernel.image, legacy[chip][48]));
                const Binary unbound = obj;
                obj.Bind(0x234512340000ull + table * 0x10000ull);
                Same(unbound, obj);
                Identity(obj, chips[chip]);
            }
    std::puts("PASS five flow grids, 35 objects, immutable table bindings, and hashes of their own for every table, the U-Net's too.");
}
