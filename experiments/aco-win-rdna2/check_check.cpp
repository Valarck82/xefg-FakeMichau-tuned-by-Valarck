// src/aco/Check.h against outputs as a GPU could leave them: no GPU or Windows needed
#include "../../src/aco/Check.h"
#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <functional>
#include <random>
#include <vector>

using Aco22::Check;
using Bytes = std::vector<unsigned char>;

struct Result { bool passed = false, wrong = false; unsigned pieces = 0; Check::Found last; };

// frame: how much is in the images. spoil: what the machine code's output looks like, from the right one
Result Run(const std::vector<Aco22::Shape>& layers, bool exact, std::function<int(unsigned)> frame,
    std::function<void(Bytes&, unsigned layer, unsigned piece)> spoil, unsigned most = 4000)
{
    Check check;
    std::mt19937 random(1);
    Result result;
    std::vector<std::vector<bool>> seen;
    for (const auto& s : layers)
        seen.emplace_back(s.Lines());
    for (unsigned recording = 0; recording < most; ++recording)
    {
        if (check.Configure(77, unsigned(layers.size())))
        {
            result.passed = true;
            for (const auto& lines : seen) // nothing was left out
                for (const bool line : lines)
                    assert(line);
            return result;
        }
        const unsigned layer = check.Step();
        if (!check.Due(layer))
            continue;
        const auto& s = layers[layer];
        const auto window = check.Next(s);
        assert(window.lines && window.bytes <= Check::Piece && window.offset % s.LineBytes() == 0);
        // The tensor with its halo at 0, and the other buffer with the fill in the piece alone
        Bytes regular(size_t(s.Lines() * s.LineBytes())), aco(regular.size());
        for (unsigned line = 0; line < s.Lines(); ++line)
            for (unsigned x = 0; x < s.width && line % s.rows && line % s.rows <= s.height; ++x)
                for (unsigned c = 0; c < 16; ++c)
                    regular[size_t(line * s.LineBytes()) + (x + 1) * 16 + c] =
                        static_cast<unsigned char>(frame(recording) ? random() % 255 - 127 : line / s.rows * 16 + c);
        Bytes right = regular;
        std::fill_n(aco.begin() + size_t(window.offset), size_t(window.bytes), Check::Unwritten);
        spoil(right, layer, result.pieces);
        for (unsigned line = 0; line < s.Lines(); ++line)
            if (line % s.rows && line % s.rows <= s.height)
                for (unsigned x = 0; x < s.width; ++x)
                    if (const size_t at = size_t(line * s.LineBytes()) + (x + 1) * 16; !right.empty())
                        std::copy_n(right.begin() + at, 16, aco.begin() + at);
        result.last = Check::Compare(regular.data() + window.offset, aco.data() + window.offset, s, window);
        ++result.pieces;
        const auto answer = check.Read(result.last, s, window, exact);
        if (answer == Check::Answer::Wrong)
        {
            result.wrong = true;
            return result;
        }
        if (answer == Check::Answer::Fine)
            for (unsigned l = 0; l < window.lines; ++l)
                seen[layer][window.line + l] = true;
    }
    return result;
}

int main()
{
    const auto shape = [](unsigned w, unsigned h, unsigned channels, unsigned halo = 2)
        { return Aco22::Shape{ w, h, channels, (w + 15) / 16 * 16 + 18, h + halo }; };
    const std::vector<Aco22::Shape> flow(6, shape(160, 90, 64)), odd{ shape(37, 11, 224), shape(1, 1, 16) },
        unet{ shape(640, 360, 16, 4), shape(320, 180, 32, 4), shape(1280, 720, 16, 4) };
    const auto game = [](unsigned) { return 1; };
    const auto fine = [](Bytes&, unsigned, unsigned) {};

    for (const auto* layers : { &flow, &odd, &unet })
        for (const bool exact : { true, false })
        {
            const auto r = Run(*layers, exact, game, fine);
            assert(r.passed && !r.wrong);
            std::printf("right: passed after %u pieces\n", r.pieces);
        }

    // Kernels that end without a word, as when the driver passes other registers
    auto r = Run(flow, true, game, [](Bytes& b, unsigned, unsigned) { b.clear(); });
    assert(r.wrong && r.pieces == 2 && r.last.missing == r.last.pixels);
    r = Run(unet, false, [](unsigned) { return 0; }, [](Bytes& b, unsigned, unsigned) { b.clear(); }); // also on an empty image
    assert(r.wrong && r.pieces == 2);

    // One wrong byte in the last layer's last row
    const auto& s = flow.back();
    r = Run(flow, true, game, [&](Bytes& b, unsigned layer, unsigned)
        { if (layer == 5) b[size_t(((s.channels / 16 - 1) * s.rows + s.height) * s.LineBytes()) + s.width * 16 + 15] ^= 1; });
    assert(r.wrong && r.last.wrong + r.last.close == 1 && r.last.x == 159 && r.last.y == 89 && r.last.channel == 63);

    // The output of the frame before
    r = Run(unet, false, game, [](Bytes& b, unsigned, unsigned) { std::rotate(b.begin(), b.begin() + 16, b.end()); });
    assert(r.wrong && r.pieces == 2);

    // The U-Net's floats may round a few bytes another way, not many, and the flow nets' integers none
    const auto near = [](size_t every) { return [every](Bytes& b, unsigned, unsigned)
        { for (size_t i = 0; i < b.size(); i += every) b[i] = static_cast<unsigned char>(b[i] == 0x7F ? 0x7E : b[i] + 1); }; };
    assert(Run(unet, false, game, near(5003)).passed);
    assert(Run(unet, false, game, near(37)).wrong);
    assert(Run(flow, true, game, near(5003)).wrong);

    // A single bad piece isn't enough, one every now and then is
    assert(Run(flow, true, game, [](Bytes& b, unsigned, unsigned piece) { if (piece == 3) b.clear(); }).passed);
    assert(Run(unet, true, game, [](Bytes& b, unsigned, unsigned piece) { if (piece % 3 == 2) b.clear(); }).wrong);

    // Empty images while the game loads don't pass, the ones after them do
    assert(!Run(flow, true, [](unsigned) { return 0; }, fine).passed);
    assert(Run(flow, true, [](unsigned i) { return int(i > 500); }, fine).passed);

    // Another size starts over, one that has passed doesn't
    Check check;
    const Aco22::Window all{ 0, 1, 0, 16 };
    const Check::Found good{ 16, 0, 0, 1, 0, 1 };
    const auto pass = [&](uint64_t key)
        {
            const auto one = Aco22::Shape{ 1, 1, 16, 34, 1 };
            assert(!check.Configure(key, 1) && check.Due(0) && !check.Due(1));
            assert(check.Read(good, one, all, true) == Check::Answer::Fine && check.Passed() && check.Compared());
        };
    pass(1);
    const auto generation = check.Generation();
    pass(2);
    assert(check.Generation() != generation && check.Configure(1, 1) && check.Configure(2, 1) && !check.Configure(3, 1));
    // Without any kernel there's nothing to compare
    check.Skip();
    assert(check.Passed() && !check.Compared());

    // What the machine code runs into: the halo and what is past the image stay at 0, or the next layer would read them
    const auto t = shape(37, 11, 32);
    const Aco22::Window some{ 9, 14, 9 * t.LineBytes(), 14 * t.LineBytes() };
    Bytes piece(size_t(some.bytes), 0x11);
    Check::Fill(piece.data(), t, some);
    for (unsigned l = 0; l < some.lines; ++l)
        for (unsigned x = 0; x < t.padded * 16; ++x)
        {
            const unsigned row = (some.line + l) % t.rows, pixel = x / 16;
            const bool image = row >= 1 && row <= t.height && pixel >= 1 && pixel <= t.width;
            assert(piece[size_t(l * t.LineBytes()) + x] == (image ? Check::Unwritten : 0));
        }

    // In use: nothing before it has passed, then every piece of every layer comes up, more seldom after a while
    {
        Check watched;
        assert(!watched.Configure(5, 1) && !watched.Watch());
        watched.Skip();
        const Check::Found bad{ 1 << 16, 300, 0, 1 << 12, 0, 1 << 12 }, close{ 1 << 16, 0, 200, 1 << 12, 0, 1 << 12 },
            right{ 1 << 16, 0, 0, 1 << 12, 0, 1 << 12 };
        std::vector<std::vector<bool>> seen(6, std::vector<bool>(s.Lines()));
        unsigned pieces = 0, early = 0;
        for (unsigned recording = 0; recording < 3200000; ++recording)
        {
            if (!watched.Watch())
                continue;
            const unsigned layer = watched.WatchLayer(6);
            const auto window = watched.WatchPiece(s);
            assert(layer < 6 && window.lines && window.line + window.lines <= s.Lines() && window.bytes <= Check::WatchedPiece);
            for (unsigned l = 0; l < window.lines; ++l)
                seen[layer][window.line + l] = true;
            assert(watched.ReadWatched(right, true) == Check::Answer::Fine);
            early += recording < Check::Trusted * Check::Often;
            ++pieces;
        }
        for (const auto& lines : seen)
            for (const bool line : lines)
                assert(line);
        assert(early == Check::Trusted && pieces > 12000 && pieces < 13000);

        // A wrong one: the same layer and piece in the very next recording. The second one ever ends it
        while (!watched.Watch()) {}
        const unsigned layer = watched.WatchLayer(6);
        const auto window = watched.WatchPiece(s);
        assert(watched.ReadWatched(bad, false) == Check::Answer::Repeat);
        assert(watched.Watch() && watched.WatchLayer(6) == layer && watched.WatchPiece(s).line == window.line);
        for (unsigned i = 0; i < 1000; ++i)
            assert(watched.ReadWatched(right, true) == Check::Answer::Fine);
        assert(!watched.Watch());
        assert(watched.ReadWatched(close, false) == Check::Answer::Fine); // the U-Net's rounding
        assert(watched.ReadWatched(close, true) == Check::Answer::Wrong);
    }
    {
        // Another network's piece is on its way: it counts on, and is due as soon as it's free. Another size is watched often again
        Check busy;
        busy.Configure(5, 1);
        busy.Skip();
        const Check::Found right{ 1 << 16, 0, 0, 1 << 12, 0, 1 << 12 };
        for (unsigned i = 0; i < 2 * Check::Often; ++i)
            assert(!busy.Watch(false));
        assert(busy.Watch() && !busy.Watch());
        const auto wait = [&] { unsigned n = 1; while (!busy.Watch()) ++n; return n; };
        wait();
        assert(wait() == Check::Often);
        for (unsigned i = 0; i < Check::Trusted; ++i)
            assert(!busy.Suspect() && busy.ReadWatched(right, true) == Check::Answer::Fine);
        assert(wait() == Check::Rarely);
        busy.Configure(6, 1);
        busy.Skip();
        assert(wait() == Check::Often);
    }
    {
        // A wrong piece of a layer that ACO then stops running, as when the U-Net's timing leaves it the layers 3 to 8 alone: the
        // others are watched on, and the fault still counts
        const auto s = shape(320, 180, 32, 4);
        const Check::Found bad{ 1 << 16, 300, 0, 1 << 12, 0, 1 << 12 }, right{ 1 << 16, 0, 0, 1 << 12, 0, 1 << 12 };
        const auto all = [](unsigned) { return true; };
        const auto deep = [](unsigned l) { return l >= 3 && l <= 8; };
        const auto start = [&](Check& check)
            {
                check.Configure(5, 1);
                check.Skip();
                for (unsigned layer = 12;;)
                {
                    while (!check.Watch()) {}
                    layer = check.WatchLayer(12, all);
                    check.WatchPiece(s);
                    if (!deep(layer))
                        break;
                    assert(check.ReadWatched(right, false) == Check::Answer::Fine);
                }
                assert(check.ReadWatched(bad, false) == Check::Answer::Repeat);
            };
        Check route;
        start(route);
        std::vector<bool> seen(12);
        for (unsigned recording = 0; recording < 40000; ++recording)
            if (route.Watch())
            {
                const unsigned layer = route.WatchLayer(12, deep);
                assert(layer < 12 && deep(layer));
                seen[layer] = true;
                route.WatchPiece(s);
                assert(route.ReadWatched(right, false) == Check::Answer::Fine);
            }
        for (unsigned l = 0; l < 12; ++l)
            assert(seen[l] == deep(l));
        assert(route.WatchLayer(12, [](unsigned) { return false; }) == 12);
        assert(route.ReadWatched(bad, false) == Check::Answer::Wrong);

        // The same with another size, whose check comes first
        Check size;
        start(size);
        assert(!size.Configure(6, 1) && !size.Watch());
        size.Skip();
        assert(size.Passed() && !size.Watch()); // no longer in every recording
        while (!size.Watch()) {}
        assert(size.WatchLayer(12, deep) < 12);
        assert(size.ReadWatched(bad, false) == Check::Answer::Wrong);
    }
    std::puts("PASS");
}
