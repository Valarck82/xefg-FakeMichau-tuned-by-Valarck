// C++20. Pass the generated flow directory to check the exact bytes before binding.
#include "../../src/aco/Flow.h"
#include <array>
#include <cassert>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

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
            uint64_t before, after;
            std::memcpy(&before, obj.bytes + obj.hash, 8);
            constexpr uint64_t addr = 0x234512340000ull;
            obj.Bind(addr);
            std::memcpy(&lo, obj.bytes + Lo, 4);
            std::memcpy(&hi, obj.bytes + Hi, 4);
            std::memcpy(&after, obj.bytes + obj.hash, 8);
            assert((uint64_t(hi) << 32 | lo) == addr && (before ^ after) == addr);
        }
    }
    std::puts("PASS five flow grids, 35 objects and immutable table bindings.");
}
