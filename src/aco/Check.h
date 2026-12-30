// Whether ACO's machine code writes what the regular kernels do on this GPU and driver, before any of it is used.
// The driver loads the objects without looking into them: one that passes registers another way leaves kernels that end
// without a word or write something else, and the timing alone would take those for the fastest ones.
// The game's own frames are the test. A regular pass runs as always, and the machine code runs once more on the same
// input where nothing that is shown reads it. A piece of both outputs is compared on the CPU some recordings later, one
// piece at a time, until every byte of every layer has been seen.
// A fault that only comes now and then may still get past that. So once the machine code is in use the check goes on the
// other way round: every few recordings the regular kernel runs one of its layers again and a piece of both is compared.
#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace Aco22
{
    // The port's tensors: 16 channels of a pixel next to each other, a pixel of halo on the left and a row above
    struct Shape
    {
        uint32_t width = 0, height = 0, channels = 0, padded = 0, rows = 0;
        uint32_t Lines() const { return channels / 16 * rows; }
        uint64_t LineBytes() const { return uint64_t(padded) * 16; }
    };

    struct Window
    {
        uint32_t line = 0, lines = 0;
        uint64_t offset = 0, bytes = 0;
    };

    class Check
    {
    public:
        static constexpr uint32_t Piece = 512 * 1024;  // of a tensor, compared at once
        static constexpr unsigned char Unwritten = 0xA5; // what the machine code's buffer holds before it runs
        static constexpr uint32_t Pause = 60;          // recordings until the frames may have more in them
        // While the machine code is in use. Each piece costs its frame a layer more, so they are few and small: recordings between two
        // of a network's, and right ones at a size until it's Rarely
        static constexpr uint32_t Often = 48, Rarely = 256, Trusted = 64;
        static constexpr uint32_t WatchedPiece = 128 * 1024;

        struct Found
        {
            uint64_t bytes = 0, wrong = 0, close = 0;      // close: 1 apart
            uint64_t pixels = 0, missing = 0, varied = 0;  // missing: not written at all. varied: unlike the one before
            uint32_t x = 0, y = 0, channel = 0;            // the first difference
            int regular = 0, aco = 0;
        };

        // What the layer's own tensor holds in a piece before the machine code runs into it: the halo stays at 0
        static void Fill(unsigned char* piece, const Shape& shape, const Window& window)
        {
            std::memset(piece, 0, size_t(window.bytes));
            for (uint32_t l = 0; l < window.lines; ++l)
                if (const uint32_t row = (window.line + l) % shape.rows; row && row <= shape.height)
                    std::memset(piece + l * shape.LineBytes() + 16, Unwritten, size_t(shape.width) * 16);
        }

        static Found Compare(const unsigned char* regular, const unsigned char* aco, const Shape& shape, const Window& window)
        {
            Found f;
            unsigned char unwritten[16];
            std::memset(unwritten, Unwritten, sizeof(unwritten));
            for (uint32_t l = 0; l < window.lines; ++l)
            {
                const uint32_t line = window.line + l, row = line % shape.rows;
                if (!row || row > shape.height) // the halo isn't written by either
                    continue;
                const auto* a = regular + l * shape.LineBytes() + 16;
                const auto* b = aco + l * shape.LineBytes() + 16;
                f.pixels += shape.width;
                f.bytes += uint64_t(shape.width) * 16;
                for (uint32_t x = 1; x < shape.width; ++x)
                    f.varied += std::memcmp(a + x * 16, a + x * 16 - 16, 16) != 0;
                if (!std::memcmp(a, b, size_t(shape.width) * 16))
                    continue;
                for (uint32_t x = 0; x < shape.width; ++x)
                {
                    const auto *p = a + x * 16, *q = b + x * 16;
                    if (!std::memcmp(p, q, 16))
                        continue;
                    f.missing += !std::memcmp(q, unwritten, 16);
                    for (uint32_t c = 0; c < 16; ++c)
                    {
                        if (p[c] == q[c])
                            continue;
                        const int want = static_cast<signed char>(p[c]), got = static_cast<signed char>(q[c]);
                        if (!f.wrong && !f.close)
                            f.x = x, f.y = row - 1, f.channel = line / shape.rows * 16 + c, f.regular = want, f.aco = got;
                        ++(std::abs(want - got) == 1 ? f.close : f.wrong);
                    }
                }
            }
            return f;
        }

        // A network's kernels at one size. True once all have passed, also if that was some sizes ago
        bool Configure(uint64_t workload, uint32_t count)
        {
            if (key != workload)
            {
                key = workload;
                steps = count;
                ++generation;
                doubts = suspect = 0; // the piece in doubt was of the other size
                trust = 0;            // and so were the objects
                Start();
                done = std::find(known.begin(), known.end(), workload) != known.end();
            }
            return done;
        }

        bool Passed() const { return done; }
        uint32_t Step() const { return step; }
        uint32_t Generation() const { return generation; }
        bool Compared() const { return pixels != 0; }

        // Once per recording that could run step
        bool Due(uint32_t of)
        {
            if (done || of != step)
                return false;
            if (wait)
                --wait;
            return !wait;
        }

        // The step's next piece, whole lines
        Window Next(const Shape& shape) const
        {
            const uint32_t fit = uint32_t(std::max<uint64_t>(Piece / shape.LineBytes(), 1));
            const uint32_t lines = std::min(fit, shape.Lines() - line);
            return { line, lines, line * shape.LineBytes(), lines * shape.LineBytes() };
        }

        // The step has no kernel to check
        void Skip()
        {
            if (!done)
                Forward();
        }

        enum class Answer { Fine, Repeat, Wrong };
        // exact: every byte has to be the same. The U-Net's scales are floats, and a compiler may round a product
        // and a sum once or twice: there a few may be 1 apart
        Answer Read(const Found& found, const Shape& shape, const Window& window, bool exact)
        {
            if (Bad(found, exact))
            {
                if (doubted || ++doubts > 3) // twice in a row, on other frames, or every now and then
                    return Answer::Wrong;
                doubted = true;
                return Answer::Repeat;
            }
            doubted = false;
            pixels += found.pixels;
            varied += found.varied;
            line = window.line + window.lines;
            if (line >= shape.Lines())
                Forward();
            return Answer::Fine;
        }

        // Once per recording whose frame the machine code made: whether a piece of it is compared. free: one can be, else it's the next
        // recording where that is so
        bool Watch(bool free = true)
        {
            if (!done || ++since < (suspect ? 1 : trust < Trusted ? Often : Rarely) || !free)
                return false;
            since = 0;
            return true;
        }

        // Which of count layers, of those that the machine code runs now, and which of its pieces. The same layer again after a
        // wrong one, unless the regular kernel has it by now: then any, and the fault still counts. count: it runs none
        template <class Runs>
        uint32_t WatchLayer(uint32_t count, Runs&& runs)
        {
            if (suspect && layer < count && runs(layer))
                return layer;
            suspect = 0;
            const uint32_t first = Random() % count;
            for (uint32_t i = 0; i < count; ++i)
                if (layer = (first + i) % count; runs(layer))
                    return layer;
            return count;
        }
        uint32_t WatchLayer(uint32_t count) { return WatchLayer(count, [](uint32_t) { return true; }); }
        Window WatchPiece(const Shape& shape)
        {
            const uint32_t lines = std::min(uint32_t(std::max<uint64_t>(WatchedPiece / shape.LineBytes(), 1)), shape.Lines());
            const uint32_t first = suspect ? std::min(line, shape.Lines() - lines) : Random() % (shape.Lines() - lines + 1);
            line = first;
            return { first, lines, first * shape.LineBytes(), lines * shape.LineBytes() };
        }

        // Of a watched piece. What was shown was already wrong: the second one ever is enough, whenever it comes
        Answer ReadWatched(const Found& found, bool exact)
        {
            if (Bad(found, exact))
            {
                suspect = 8;
                return ++faults >= 2 ? Answer::Wrong : Answer::Repeat;
            }
            suspect -= suspect != 0;
            ++watched;
            ++trust;
            return Answer::Fine;
        }
        uint32_t Watched() const { return watched; }
        bool Suspect() const { return suspect != 0; } // the last pieces of what is shown had a wrong one

    private:
        static bool Bad(const Found& found, bool exact)
        {
            return found.wrong || found.close * (exact ? 1 : 256) > (exact ? 0 : found.bytes);
        }

        uint32_t Random()
        {
            seed = seed * 1664525 + 1013904223;
            return seed >> 8;
        }

        void Start()
        {
            step = line = wait = 0;
            pixels = varied = 0;
            doubted = done = false;
        }

        void Forward()
        {
            line = 0;
            if (++step < steps)
                return;
            // An empty image, as while the game loads, shows no more than that something is written
            if (varied * 16 < pixels)
            {
                Start();
                wait = Pause;
                return;
            }
            done = true;
            known[next++ % known.size()] = key;
        }

        uint64_t key = 0, pixels = 0, varied = 0;
        uint32_t steps = 0, step = 0, line = 0, wait = 0, generation = 0, next = 0, doubts = 0;
        uint32_t since = 0, watched = 0, trust = 0, faults = 0, suspect = 0, layer = 0, seed = 1; // in use
        bool doubted = false, done = false;
        std::array<uint64_t, 8> known{}; // keys aren't 0
    };
}
