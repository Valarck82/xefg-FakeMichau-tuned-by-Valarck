// The flow nets' native kernels run on check_unet.cpp's RDNA 2 emulator against PortConvDot.comp's arithmetic: every byte of
// the output, and what src/aco/Check.h says of it, also when the kernels end without writing as on a driver that passes the
// registers another way. check_flow_bytes KIND CHIP: 0 ACO256, 1 ACO64, 2 to 4 the coarse net's; 0 to 6 gfx1030 to gfx1036
#define main unet_main
#include "check_unet.cpp"
#undef main
#include "../../src/aco/Check.h"

int main(int argc, char** argv)
{
    using namespace Aco22;
    constexpr const unsigned char* legacy[] { gfx1030, upload, gfx1032, gfx1033, gfx1034, gfx1035, gfx1036 };
    const char* names[] { "Legacy refine 256", "Refine 64", "Coarse small", "Coarse medium", "Coarse large" };
    if (argc < 2)
        Fail("check_flow_bytes KIND CHIP");
    int kindOnly = atoi(argv[1]);
    U chip = argc > 2 ? atoi(argv[2]) : 1;
    {
        U k = kindOnly;
        auto kind = Flow(k);
        U C = k < 2 ? 64 : 224;
        vector<pair<U, U>> sizes = k < 2 ? vector<pair<U, U>> { { 160, 90 }, { 37, 11 }, { 61, 34 } }
                                         : vector<pair<U, U>> { { 40, 23 }, { 30, 17 }, { 7, 3 }, { 27, 12 } };
        for (auto [W, H] : sizes)
            for (int ex = 0; ex < 2; ex++)
            {
                mt19937 random(k * 100 + W + ex);
                U WP = (W + 15) / 16 * 16 + 18, inWP = WP + (ex ? 16 : 0), bytesT = C / 16 * (H + 2) * WP * 16 + 65536,
                  inB = C / 16 * (H + 2) * inWP * 16 + 65536;
                Memory m;
                m.buffers.reserve(6);
                auto add = [&](uint64_t va, U b) -> vector<U>&
                {
                    m.buffers.push_back({ va, vector<U>(b / 4) });
                    for (auto& x : m.buffers.back().data)
                        x = random();
                    return m.buffers.back().data;
                };
                const uint64_t A = 0x801'2340'0000, Bw = 0x12'fff0'0000, P = 0x23ff'0001'0000, O = 0x9'8765'0000,
                               T = 0x2345'9234'0000;
                auto& in = add(A, inB);
                auto& wt = add(Bw, C * C * 9);
                auto& pa = add(P, C * 8);
                auto& out = add(O, bytesT);
                auto& words = add(T, 4096);
                for (U i = 0; i < C; i++)
                {
                    pa[2 * i] = U(I(random() % 100001) - 50000);
                    pa[2 * i + 1] = ex ? U(-I(random() % 700)) : random() % 700;
                }
                U clampV = ex ? 1u << 17 : 1u << 19;
                U kw[12] { W, H, WP, ex ? 1500u : 2000u, (k < 2 ? 21u : 22u) | ((k < 2 ? 20u : 21u) << 8), 0, H, inWP,
                    clampV, 0x58544632, 0xBA75C819, 0x079EFACE };
                auto grid = DispatchGrid(kind, W, H);
                Table t;
                copy_n(kw, 12, t.words);
                t.words[12] = grid.spatial;
                if (!t.Add(1, A, inB) || !t.Add(2, Bw, wt.size() * 4) || !t.Add(3, P, pa.size() * 4) || !t.Add(4, O, bytesT))
                    Fail("t");
                fill(words.begin(), words.end(), 0);
                copy_n(t.words, 48, words.begin());
                Binary obj;
                if (!obj.Load(kind, legacy[chip]))
                    Fail("load");
                obj.Bind(T);
                auto field = [&](string n)
                {
                    string b((const char*)obj.bytes, obj.size);
                    auto* p = obj.bytes + b.find(n) + n.size();
                    return *p < 128 ? U(*p) : *p == 0xCC ? U(p[1]) : *p == 0xCD ? U(p[1]) << 8 | p[2] : (Fail("md"), 0u);
                };
                Program prog { Decode(obj), grid.threads, field(".vgpr_count"), field(".lds_size") };
                auto before = out;
                Group(prog, m, grid.x, 0, random);
                Group(prog, m, 0, grid.y, random);
                words[9] ^= 1;
                Group(prog, m, 0, 0, random);
                words[9] ^= 1;
                if (out != before)
                    Fail("guard");
                for (U y = 0; y < grid.y; y++)
                    for (U x = 0; x < grid.x; x++)
                        Group(prog, m, x, y, random);
                auto exp = before;
                U CB = C / 16;
                uint64_t mid = 0, tot = 0;
                for (U oc = 0; oc < C; oc++)
                    for (U y = 0; y < H; y++)
                        for (U x = 0; x < W; x++)
                        {
                            I s = 0;
                            for (U tap = 0; tap < 9; tap++)
                                for (U cb = 0; cb < CB; cb++)
                                    for (U d = 0; d < 4; d++)
                                    {
                                        size_t px
                                            = (size_t(cb) * (H + 2) * inWP + (y + tap / 3) * inWP + x + tap % 3) * 4 + d;
                                        s += I(Dot(in[px],
                                            wt[(oc / 16) * (9 * CB * 64) + (oc % 16) * 4 + (tap * CB + cb) * 64 + d]));
                                    }
                            I v = s + I(pa[2 * oc]), neg = I(pa[2 * oc + 1]);
                            v = clamp(v, -I(clampV), I(clampV) - 1);
                            U sp = kw[4] & 31, sn = kw[4] >> 8 & 31;
                            I r = ((I(kw[3]) * max(v, 0) + I(1u << ((sp + 31) & 31))) >> sp)
                                + ((min(v, 0) * neg + I(1u << ((sn + 31) & 31))) >> sn);
                            r = clamp(r, -128, 127);
                            mid += r != -128 && r != 127 && r != 0;
                            tot++;
                            auto& e = exp[((oc / 16) * (H + 2) * WP + (y + 1) * WP + x + 1) * 4 + oc % 16 / 4];
                            e = (e & ~(0xffu << (8 * (oc % 4)))) | (U(r) & 0xff) << (8 * (oc % 4));
                        }
                {
                    Aco22::Shape shape { W, H, C, WP, H + 2 };
                    Aco22::Window all { 0, shape.Lines(), 0, shape.Lines() * shape.LineBytes() };
                    auto bytes = [](const vector<U>& v) { return reinterpret_cast<const unsigned char*>(v.data()); };
                    auto same = Check::Compare(bytes(exp), bytes(out), shape, all);
                    if (same.wrong || same.close || same.pixels != uint64_t(W) * H * C / 16)
                        Fail("Check: a right output");
                    vector<U> untouched(out.size(), 0xA5A5A5A5);
                    auto none = Check::Compare(bytes(exp), bytes(untouched), shape, all);
                    if (none.missing != none.pixels)
                        Fail("Check: an unwritten output");
                }
                U diff = 0;
                for (size_t i = 0; i < out.size(); i++)
                    diff += out[i] != exp[i];
                if (diff || m.outside)
                    Fail("bytes");
                printf("%-18s chip %u %3ux%-3u %s words differ %u (outside reads %u, %.0f%% unclamped)\n", names[k], chip, W,
                    H, ex ? "b" : "a", diff, m.outside, 100. * mid / tot);
                fflush(stdout);
            }
    }
    puts("PASS");
}
