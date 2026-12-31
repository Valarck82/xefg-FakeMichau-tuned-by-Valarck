// Runs Overclockers' kernels for RDNA 3 and 4 as src/aco/OverclockersObjects.h has them on check_unet.cpp's emulator, with the
// instructions of GFX11 and GFX12 that they use, and compares every output byte with the layer computed in plain C++: each kernel of
// each network as src/aco/Overclockers.h picks and dispatches it. The whole object runs, from the registers that the driver's metadata
// names: the tables of XeFG's descriptors, and the spilled root constants with the buffers' descriptors. The matrix multiply-add has the
// register layouts that Mesa's radv_nir_lower_cooperative_matrix.c gives for each generation. What only hardware shows isn't checked:
// waits and hazards, the driver's import and its own descriptors, speed.
// C++23, clang's llvm-objdump. usage: check_overclockers [machine, all without it: 65 70 71 68 72 78]
#define CHECK_MATRIX
#include "check_unet.cpp"
#include "../../src/aco/Overclockers.h"
#include <utility>
using namespace Aco22;

struct Texture { U width, height; vector<U> data; };
vector<Texture> Textures;
U GroupZ = 0;
constexpr uint64_t VaCode = 0x2345'7000'0000; // the tables are in the same 4 GB, as the driver has them
constexpr U Ttmp0 = 108, Scc = 127; // where src_scc is put for an instruction that reads it

string Replaced(string s, const char* a, const char* b) { if (const auto at = s.find(a); at != string::npos) s.replace(at, strlen(a), b); return s; }

function<void(Wave&, const Op&)> MoreOps(Op& op, bool gfx12)
{
    string& n = op.name;
    static const map<string, string> renamed{ { "s_add_co_u32", "s_add_u32" }, { "s_add_co_i32", "s_add_i32" }, { "s_sub_co_i32", "s_sub_i32" },
        { "s_sub_co_u32", "s_sub_u32" }, { "s_addk_co_i32", "s_addk_i32" }, { "s_and_not1_b32", "s_andn2_b32" }, { "s_barrier_wait", "s_barrier" } };
    if (const auto it = renamed.find(n); it != renamed.end()) n = it->second;
    if (n.starts_with("s_load_b") || n.starts_with("buffer_load_b") || n.starts_with("buffer_store_b"))
    {
        const auto at = n.rfind('b');
        const U dwords = U(stoul(n.substr(at + 1))) / 32;
        n = n.substr(0, at) + (dwords == 1 ? "dword" : "dwordx" + to_string(dwords));
    }
    n = Replaced(n, "ds_load_", "ds_read_");
    n = Replaced(n, "ds_store_2addr_", "ds_write2_");
    n = Replaced(n, "ds_store_", "ds_write_");
    // XeFG's textures: the descriptor's first word says which one (Texture)
    if (n == "image_load" || n == "image_store") return [gfx12, store = n == "image_store"](Wave& w, const Op& o)
        {
            const U mask = Mod(o, "dmask");
            if ((store && mask != 15) || o.mods.at("dim") != "SQ_RSRC_IMG_2D") Fail(o.text);
            auto& t = Textures.at(w.s[o.args.back().value]);
            for (U l = 0; l < Lanes; l++)
            {
                if (!(w.s[Exec] >> l & 1)) continue;
                // This LLVM leaves v0 as GFX12's second coordinate out
                const U x = Read(w, o.args[1], l), y = o.args.size() == 4 ? Read(w, o.args[2], l) : gfx12 && o.args[1].count == 1 ? w.v[0][l] : Read(w, o.args[1], l, 1);
                const bool in = x < t.width && y < t.height;
                if (store && !in) Fail("store outside the texture");
                for (U c = 0; c < 4; c++)
                    if (store) t.data[(y * t.width + x) * 4 + c] = w.v.at(o.args[0].value + c)[l];
                    else if (mask >> c & 1) w.v.at(o.args[0].value + popcount(mask & ((1u << c) - 1)))[l] = in ? t.data[(y * t.width + x) * 4 + c] : 0;
            }
        };
    if (n == "v_swap_b32") return [](Wave& w, const Op& o)
        {
            for (U l = 0; l < Lanes; l++)
                if (w.s[Exec] >> l & 1) std::swap(w.v.at(o.args[0].value)[l], w.v.at(o.args[1].value)[l]);
        };
    // v_swap_b16, which this LLVM doesn't know: bit 7 of a register's number is its high half
    if (n == ".long")
        if (const U code = U(std::stoul(op.text.substr(op.text.find("0x")), nullptr, 16)); code >> 25 == 0x3F && (code >> 9 & 0xFF) == 0x66 && code >> 8 & 1)
            return [a = code >> 17 & 0xFF, b = code & 0xFF](Wave& w, const Op&)
                {
                    for (U l = 0; l < Lanes; l++)
                    {
                        if (!(w.s[Exec] >> l & 1)) continue;
                        U &x = w.v.at(a & 127)[l], &y = w.v.at(b & 127)[l];
                        const U sx = a >> 7 << 4, sy = b >> 7 << 4, hx = x >> sx & 0xFFFF, hy = y >> sy & 0xFFFF;
                        x = (x & ~(0xFFFFu << sx)) | hy << sx;
                        y = (y & ~(0xFFFFu << sy)) | hx << sy;
                    }
                };
    if (n == "s_getpc_b64") return [](Wave& w, const Op& o)
        {
            Scalar(w, o.args[0], U(VaCode) + o.address + 4);
            Scalar(w, o.args[0], U(VaCode >> 32) | 0xABCD0000, 1); // what is above the address isn't said
        };
    if (n == "s_barrier" && op.args.size()) op.args.clear();
    if (n == "s_delay_alu" || n.starts_with("s_wait_") || n == "s_sendmsg" || n == "s_barrier_signal") return [](Wave&, const Op&) {};

    const auto each = [](auto f) { return [f](Wave& w, const Op& o) { for (U l = 0; l < Lanes; l++) if (w.s[Exec] >> l & 1) f(w, o, l); }; };
    const auto dst = [](Wave& w, const Op& o, U l) -> U& { return w.v.at(o.args[0].value)[l]; };
    if (n == "v_wmma_i32_16x16x16_iu8") return [gfx12](Wave& w, const Op& o)
        {
            if (!o.mods.contains("neg_lo") || o.mods.at("neg_lo") != "[1,1,0]") Fail("signs of " + o.text);
            if (w.s[Exec] != ~0u) Fail("a multiply-add without all lanes");
            const U dwords = gfx12 ? 2 : 4;
            if (o.args[0].count != 8 || o.args[1].count != dwords || o.args[2].count != dwords) Fail("registers of " + o.text);
            const auto element = [&](const Operand& m, U line, U k) // A's row or B's column line
                {
                    const U lane = gfx12 ? k / 8 * 16 + line : line, at = gfx12 ? k % 8 : k;
                    const U x = w.v.at(m.value + at / 4)[lane];
                    // Both halves of a wave have the whole operand on GFX11
                    if (!gfx12 && x != w.v.at(m.value + at / 4)[lane + 16]) Fail("halves that differ in " + o.text);
                    return I(int8_t(x >> (8 * (at % 4))));
                };
            vector<Lane> out(8);
            for (U row = 0; row < 16; row++)
                for (U column = 0; column < 16; column++)
                {
                    const U lane = column + 16 * (gfx12 ? row / 8 : row % 2), r = gfx12 ? row % 8 : row / 2;
                    I sum = o.args[3].kind == Operand::Constant ? I(o.args[3].value) : I(w.v.at(o.args[3].value + r)[lane]);
                    for (U k = 0; k < 16; k++) sum += element(o.args[1], row, k) * element(o.args[2], column, k);
                    out[r][lane] = U(sum);
                }
            for (U r = 0; r < 8; r++) w.v.at(o.args[0].value + r) = out[r];
        };
    if (n == "v_permlanex16_b32") return [](Wave& w, const Op& o)
        {
            const Lane in = w.v.at(o.args[1].value);
            for (U l = 0; l < Lanes; l++)
                if (w.s[Exec] >> l & 1)
                    w.v.at(o.args[0].value)[l] = in[(l / 16 ^ 1) * 16 + (Read(w, o.args[l % 16 < 8 ? 2 : 3], l) >> (4 * (l % 8)) & 15)];
        };
    if (n == "v_max_i32_dpp") return [](Wave& w, const Op& o)
        {
            if (o.mods.at("quad_perm") != "[1,0,3,2]" || w.s[Exec] != ~0u) Fail(o.text);
            const Lane a = w.v.at(o.args[1].value), b = w.v.at(o.args[2].value);
            for (U l = 0; l < Lanes; l++) w.v.at(o.args[0].value)[l] = U(max(I(a[l ^ 1]), I(b[l])));
        };
    if (n == "v_perm_b32") return each([=](Wave& w, const Op& o, U l)
        {
            const uint64_t from = uint64_t(Read(w, o.args[1], l)) << 32 | Read(w, o.args[2], l);
            const U select = Read(w, o.args[3], l);
            U x = 0;
            for (U i = 0; i < 4; i++)
            {
                const U s = select >> (8 * i) & 255;
                // 8 to 11: the sign of a 16-bit half. 12: 0, above it 255
                const U byte = s < 8 ? U(from >> (8 * s) & 255) : s < 12 ? (from >> (16 * (s - 8) + 15) & 1 ? 255 : 0) : s == 12 ? 0 : 255;
                x |= byte << (8 * i);
            }
            dst(w, o, l) = x;
        });
    if (n == "v_maxmin_i32") return each([=](Wave& w, const Op& o, U l) { dst(w, o, l) = U(min(max(I(Read(w, o.args[1], l)), I(Read(w, o.args[2], l))), I(Read(w, o.args[3], l)))); });
    if (n == "v_and_or_b32") return each([=](Wave& w, const Op& o, U l) { dst(w, o, l) = (Read(w, o.args[1], l) & Read(w, o.args[2], l)) | Read(w, o.args[3], l); });
    if (n == "v_bfe_i32") return each([=](Wave& w, const Op& o, U l)
        {
            const U at = Read(w, o.args[2], l) & 31, bits = Read(w, o.args[3], l) & 31;
            dst(w, o, l) = !bits ? 0 : U(I(Read(w, o.args[1], l) >> at << (32 - bits)) >> (32 - bits));
        });
    if (n == "v_mbcnt_lo_u32_b32") return each([=](Wave& w, const Op& o, U l) { dst(w, o, l) = U(popcount(Read(w, o.args[1], l) & ((1u << l) - 1))) + Read(w, o.args[2], l); });
    if (n == "v_fmac_f32_e32" || n == "v_dual_fmac_f32") return each([=](Wave& w, const Op& o, U l) { dst(w, o, l) = B(fma(Fl(Read(w, o.args[1], l)), Fl(Read(w, o.args[2], l)), Fl(dst(w, o, l)))); });
    if (n == "v_dual_cndmask_b32") return each([=](Wave& w, const Op& o, U l) { dst(w, o, l) = Read(w, o.args[w.s[Vcc] >> l & 1 ? 2 : 1], l); });
    n = Replaced(n, "v_dual_", "v_");
    if (n.starts_with("v_cmp")) n = Replaced(n, "_ne_i32", "_ne_u32");
    const auto scalar = [](auto f) { return [f](Wave& w, const Op& o) { Scalar(w, o.args[0], f(Read(w, o.args[1], 0), o.args.size() > 2 ? Read(w, o.args[2], 0) : 0)); }; };
    if (n == "s_sext_i32_i16") return scalar([](U a, U) { return U(I(int16_t(a))); });
    if (n == "s_pack_ll_b32_b16") return scalar([](U a, U b) { return (a & 0xFFFF) | b << 16; });
    if (n == "s_pack_hh_b32_b16") return scalar([](U a, U b) { return a >> 16 | (b & 0xFFFF0000); });
    if (n == "s_abs_i32") return [](Wave& w, const Op& o) { const U x = U(abs(I(Read(w, o.args[1], 0)))); Scalar(w, o.args[0], x); w.scc = x != 0; };
    if (n == "s_max_i32") return [](Wave& w, const Op& o) { const I a = I(Read(w, o.args[1], 0)), b = I(Read(w, o.args[2], 0)); Scalar(w, o.args[0], U(max(a, b))); w.scc = a >= b; };
    if (n == "s_min_i32") return [](Wave& w, const Op& o) { const I a = I(Read(w, o.args[1], 0)), b = I(Read(w, o.args[2], 0)); Scalar(w, o.args[0], U(min(a, b))); w.scc = a < b; };
    if (n == "s_nor_b32") return [](Wave& w, const Op& o) { const U x = ~(Read(w, o.args[1], 0) | Read(w, o.args[2], 0)); Scalar(w, o.args[0], x); w.scc = x != 0; };
    if (n == "s_and_saveexec_b32") return [](Wave& w, const Op& o)
        {
            const U old = w.s[Exec], x = Read(w, o.args[1], 0) & old;
            Scalar(w, o.args[0], old);
            w.s[Exec] = x, w.scc = x != 0;
        };
    if (n == "v_dot4_i32_iu8") return each([=](Wave& w, const Op& o, U l)
        {
            if (!o.mods.contains("neg_lo") || o.mods.at("neg_lo") != "[1,1,0]") Fail("signs of " + o.text);
            dst(w, o, l) = Dot(Read(w, o.args[1], l), Read(w, o.args[2], l)) + Read(w, o.args[3], l);
        });
    // A quad's lanes in another order as the first operand
    if (n == "v_add_nc_u32_dpp" || n == "v_add3_u32_e64_dpp") return [perm = op.mods.at("quad_perm"), three = n[5] == '3'](Wave& w, const Op& o)
        {
            const Lane first = w.v.at(o.args[1].value);
            auto& d = w.v.at(o.args[0].value);
            Lane out = d;
            for (U l = 0; l < Lanes; l++)
                if (w.s[Exec] >> l & 1) out[l] = first[(l & ~3u) + (perm.at(1 + 2 * (l & 3)) - '0')] + Read(w, o.args[2], l) + (three ? Read(w, o.args[3], l) : 0);
            d = out;
        };
    if (n == "v_add_nc_u32_e64" && op.mods.contains("clamp")) return each([=](Wave& w, const Op& o, U l)
        { dst(w, o, l) = U(min<uint64_t>(uint64_t(Read(w, o.args[1], l)) + Read(w, o.args[2], l), ~0u)); });
    if (n == "ds_swizzle_b32") return [offset = Mod(op, "offset")](Wave& w, const Op& o)
        {
            // Its rotation of all lanes. Bit 10: to the higher ones
            if (offset >> 14 != 3 || (offset & 31)) Fail(o.text);
            const U n = offset >> 5 & 31;
            const Lane in = w.v.at(o.args[1].value);
            for (U l = 0; l < Lanes; l++)
                if (w.s[Exec] >> l & 1) w.v.at(o.args[0].value)[l] = in[(offset & 1024 ? l - n : l + n) & 31];
        };
    if (n == "v_cvt_f32_f16_e32") return each([=](Wave& w, const Op& o, U l)
        {
            const U r = o.args[1].value, h = w.v.at(r & 127)[l] >> (r & 128 ? 16 : 0) & 0xFFFF;
            if (o.args[1].kind != Operand::Vector || (h >> 10 & 31) == 31) Fail(o.text);
            const U e = h >> 10 & 31, m = h & 1023;
            const float f = e ? ldexp(float(m | 1024), int(e) - 25) : ldexp(float(m), -24);
            dst(w, o, l) = bit_cast<U>(h >> 15 ? -f : f);
        });
    if (n == "v_mov_b16_e32") return each([=, from = op.text.ends_with(".h")](Wave& w, const Op& o, U l)
        {
            if (o.text.find(".h,") != string::npos || o.args[1].kind != Operand::Vector) Fail(o.text);
            dst(w, o, l) = (dst(w, o, l) & 0xFFFF0000) | (w.v.at(o.args[1].value)[l] >> (from ? 16 : 0) & 0xFFFF);
        });
    if (n == "v_mul_hi_i32") return each([=](Wave& w, const Op& o, U l) { dst(w, o, l) = U(int64_t(I(Read(w, o.args[1], l))) * I(Read(w, o.args[2], l)) >> 32); });
    if (n == "v_max3_u32") return each([=](Wave& w, const Op& o, U l) { dst(w, o, l) = max({ Read(w, o.args[1], l), Read(w, o.args[2], l), Read(w, o.args[3], l) }); });
    if (n == "v_mad_u32_u24") return each([=](Wave& w, const Op& o, U l) { dst(w, o, l) = (Read(w, o.args[1], l) & 0xFFFFFF) * (Read(w, o.args[2], l) & 0xFFFFFF) + Read(w, o.args[3], l); });
    if (n == "v_maxmin_f32" || n == "v_maxmin_num_f32") return each([=](Wave& w, const Op& o, U l) { dst(w, o, l) = B(fmin(fmax(Fl(Read(w, o.args[1], l)), Fl(Read(w, o.args[2], l))), Fl(Read(w, o.args[3], l)))); });
    if (n == "s_bfm_b32") return scalar([](U a, U b) { return ((1u << (a & 31)) - 1) << (b & 31); });
    if (n == "s_mul_f32") return scalar([](U a, U b) { return B(Fl(a) * Fl(b)); });
    if (n == "v_s_rcp_f32") return scalar([](U a, U) { return B(1.0f / Fl(a)); });
    if (n == "s_cvt_f32_u32") return scalar([](U a, U) { return B(float(a)); });
    if (n == "s_cvt_u32_f32") return scalar([](U a, U) { return ToInt<U>(a); });
    if (n == "s_cmpk_gt_u32") return [](Wave& w, const Op& o) { w.scc = Read(w, o.args[0], 0) > (Read(w, o.args[1], 0) & 0xFFFF); };
    return nullptr;
}

vector<Op> DecodeMatrix(const vector<unsigned char>& object)
{
    const string file = "/tmp/check_overclockers_" + to_string(getpid()) + ".elf";
    FILE* f = fopen(file.c_str(), "wb");
    if (!f || fwrite(object.data(), 1, object.size(), f) != object.size() || fclose(f)) Fail("writing " + file);
    const auto lines = Disassemble(file);
    remove(file.c_str());
    vector<Op> ops;
    const auto parse = [](const string& text, U address)
        {
            Op op;
            op.text = text, op.address = address;
            const auto space = text.find(' ');
            op.name = text.substr(0, space);
            string rest = space == string::npos ? "" : text.substr(space + 1);
            // The high half of v4 in an instruction of 16-bit registers, which this LLVM takes for v132
            for (size_t at; (at = rest.find("/*Invalid register")) != string::npos;) rest.erase(at, rest.find("*/", at) + 2 - at);
            const auto& n = op.name;
            if (n.starts_with("s_wait") || n == "s_delay_alu" || n == "s_clause" || n == "s_nop" || n == "s_sendmsg") return op;
            while (!rest.empty())
            {
                const auto comma = rest.find(", ");
                string part = rest.substr(0, comma);
                rest = comma == string::npos ? "" : rest.substr(comma + 2);
                const auto end = part.find(' ');
                string mods = end == string::npos ? "" : part.substr(end + 1);
                string operand = part.substr(0, end);
                if (n.starts_with("image_") && operand.starts_with("[")) operand.erase(0, 1); // the coordinates' registers
                if (n.starts_with("image_") && operand.ends_with("]") && operand.find('[') == string::npos) operand.pop_back();
                op.args.push_back(operand.starts_with("ttmp") ? Operand{ Operand::Scalar, Ttmp0 + U(stoul(operand.substr(4))) } :
                    operand == "src_scc" ? Operand{ Operand::Scalar, Scc } : Parse(operand, text));
                while (!mods.empty())
                {
                    const auto next = mods.find(' ');
                    const string m = mods.substr(0, next);
                    mods = next == string::npos ? "" : mods.substr(next + 1);
                    static const vector<string> known{ "offset", "offset0", "offset1", "offen", "op_sel", "neg_lo", "quad_perm", "row_mask", "bank_mask", "bound_ctrl", "fi", "op_sel_hi", "dmask", "dim", "r128", "a16", "unorm", "gds", "clamp" };
                    const auto colon = m.find(':');
                    if (m.empty()) continue;
                    if (ranges::find(known, m.substr(0, colon)) == known.end()) Fail("modifier " + m + " of " + text);
                    op.mods[m.substr(0, colon)] = colon == string::npos ? "1" : m.substr(colon + 1);
                }
            }
            return op;
        };
    vector<pair<Op, Op>> pairs;
    for (const auto& l : lines)
        if (const auto two = l.text.find(" :: "); two != string::npos)
        {
            pairs.push_back({ parse(l.text.substr(0, two), l.address), parse(l.text.substr(two + 4), l.address) });
            ops.push_back({ "dual", l.text, {}, {}, l.address });
        }
        else
            ops.push_back(parse(l.text, l.address));
    size_t next = 0;
    for (auto& op : ops)
    {
        if (op.name == "dual")
        {
            // Both read before either writes
            auto [x, y] = pairs[next++];
            x.run = Compile(x), y.run = Compile(y);
            op.run = [x, y](Wave& w, const Op&)
                {
                    auto& second = w.v.at(y.args[0].value);
                    const Lane before = second;
                    y.run(w, y);
                    const Lane after = exchange(second, before);
                    x.run(w, x);
                    second = after;
                };
            continue;
        }
        if (op.name == "s_branch" || op.name.starts_with("s_cbranch"))
        {
            const U to = op.address + 4 + U(I(int16_t(op.args.at(0).value)) * 4);
            for (size_t i = 0; i < ops.size(); i++)
                if (ops[i].address == to) op.target = int(i);
            if (op.target < 0) Fail("target of " + op.text);
        }
        op.run = Compile(op);
        if (op.text.find("src_scc") != string::npos)
            op.run = [run = op.run](Wave& w, const Op& o) { w.s[Scc] = w.scc; run(w, o); };
    }
    return ops;
}

using namespace Overclockers;
struct Buffers { ::Memory memory; mt19937 random; };
constexpr uint64_t VaIn = 0x8001'2340'0000, VaWt = 0x12'fff0'0000, VaP = 0x7ff'0001'0000, VaOut = 0x9'8765'0000, VaSkip = 0x4'0000'0000, VaExtra = 0x5'1110'0000,
    VaSpill = 0x2345'9234'0000, VaTables = 0x2345'8000'1000;

vector<U>& Add(Buffers& b, uint64_t va, U bytes, bool zero = false)
{
    b.memory.buffers.push_back({ va, vector<U>(bytes / 4) });
    if (!zero) for (auto& x : b.memory.buffers.back().data) x = b.random();
    return b.memory.buffers.back().data;
}

U runs = 0;
uint64_t compared = 0, varied = 0;
map<string, bool> seen;
map<pair<Kernel, unsigned>, bool> ran;
U tables[4]; // the low halves of the descriptor tables' addresses
struct View { U words[8]; };
View BufferView(const Target& t, uint64_t va, U bytes) { return { { U(va), U(va >> 32), bytes, t.Format(), 0xBAD00001, 0xBAD00002, 0xBAD00003, 0xBAD00004 } }; }
// With the size where GFX11 and 12 have it, and the first level 0
View TextureView(U index)
{
    const U w = Textures[index].width - 1, h = Textures[index].height - 1;
    return { { index, 1 | w << 30, w >> 2 | h << 14, 0, 0xBAD10004, 0xBAD10005, 0xBAD10006, 0xBAD10007 } };
}

// views: slot and descriptor of a root table
void Run(const Target& target, const Pass& pass, Buffers& b, const vector<pair<U, View>>& views, const string& what)
{
    static map<pair<Kernel, unsigned>, Program> programs;
    if (!pass.Valid()) Fail("the pass of " + what);
    auto& program = programs[{ pass.kernel, target.machine }];
    if (program.ops.empty())
    {
        const auto* object = Find(target, pass.kernel);
        vector<unsigned char> bytes(MostBytes);
        if (!object || !Load(*object, bytes.data(), bytes.size()) || bytes[48] != target.machine) Fail("object of " + what);
        bytes.resize(object->bytes);
        const string text(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        const auto field = [&](const string& name)
            {
                const auto* p = bytes.data() + text.find(name) + name.size();
                return *p < 128 ? U(*p) : *p == 0xCC ? U(p[1]) : *p == 0xCD ? U(p[1]) << 8 | p[2] : (Fail("metadata"), 0u);
            };
        program = { DecodeMatrix(bytes), Threads, field(".vgpr_count"), field(".lds_size") };
    }
    ran[{ pass.kernel, target.machine }] = true;
    // The driver's: 16 bytes of its own, then the constants. What the pass doesn't set isn't known
    auto& spill = Add(b, VaSpill, 4096);
    copy_n(pass.words, pass.used, spill.begin() + 4);
    for (U i = 0; i < 4; i++) tables[i] = b.random();
    for (const auto& [slot, view] : views)
    {
        const uint64_t va = VaTables + slot * 0x100000ull;
        auto& table = Add(b, va, 64);
        copy_n(view.words, 8, table.begin());
        tables[slot - 1] = U(va);
    }
    for (U z = 0; z < pass.z; z++)
        for (U y = 0; y < pass.y; y++)
            for (U x = 0; x < pass.x; x++)
            {
                GroupZ = z;
                Group(program, b.memory, x, y, b.random);
            }
}

void Compare(const vector<U>& output, const vector<U>& expected, const string& what, const Pass& pass)
{
    U different = 0;
    for (size_t i = 0; i < output.size(); i++) different += output[i] != expected[i];
    if (getenv("SHOW")) for (size_t i = 0, n = 0; i < output.size() && n < 12; i++) if (output[i] != expected[i]) n++, printf("%zu: %08x for %08x\n", i, output[i], expected[i]);
    if (different) Fail(what + ": " + to_string(different) + " words differ");
    if (getenv("VERBOSE")) printf("%s: the same bytes, %u x %u x %u groups\n", what.c_str(), pass.x, pass.y, pass.z), fflush(stdout);
    runs++;
}

void Put(vector<U>& expected, U dword, U k, U b)
{
    auto& e = expected[dword];
    e = (e & ~(0xFFu << (8 * k))) | (b & 0xFF) << (8 * k);
    b &= 0xFF, compared++, varied += b != 0 && b != 127 && b != 0x80;
}

// The port's tensors: a halo of zeros around the image, anything in what is left of a line
Overclockers::Tensor Sized(uint64_t va, U w, U h, U channels, U halo)
{
    const U padded = (w + 15) / 16 * 16 + 18, rows = h + halo;
    return { { va, channels / 16 * rows * padded * 16ull + 65536 }, w, h, channels, padded, rows };
}
U At(const Overclockers::Tensor& t, U x, U y, U c) { return ((c / 16 * t.rows + y) * t.padded + x) * 4 + c % 16 / 4; } // x and y with the halo
I ByteAt(const Overclockers::Tensor& t, const vector<U>& d, U x, U y, U c) { return int8_t(d[At(t, x, y, c)] >> (8 * (c % 4))); }
vector<U>& AddTensor(Buffers& b, const Overclockers::Tensor& t, bool positive = false)
{
    auto& d = Add(b, t.memory.va, U(t.memory.bytes), true);
    for (U cb = 0; cb < t.channels / 16; cb++)
        for (U y = 1; y <= t.height; y++)
            for (U x = 1; x <= t.width; x++)
                for (U k = 0; k < 4; k++) d[((cb * t.rows + y) * t.padded + x) * 4 + k] = b.random() & (positive ? 0x7F7F7F7F : ~0u);
    return d;
}

I Scaled(I x, U s, U shift) { return I(U(x) * s + (1u << ((shift - 1) & 31))) >> shift; }
I Requant(I sum, const vector<U>& p, U oc, U posScale, U shifts, I limit)
{
    const I v = clamp(sum + I(p[2 * oc]), -limit, limit - 1);
    return clamp(Scaled(max(v, 0), posScale, shifts & 31) + Scaled(min(v, 0), p[2 * oc + 1], shifts >> 8 & 31), -128, 127);
}
void Params(vector<U>& p, mt19937& random, U channels, U spread)
{
    for (U i = 0; i < channels; i++) p[2 * i] = U(I(random() % (2 * spread)) - I(spread)), p[2 * i + 1] = U(I(random() % 200) - 60);
}

constexpr U Shifts = 20 | 19 << 8;

// Layers 1 to 7 of a flow net. The weights in the port's tiles of PortConv.comp
I ConvSum(const Overclockers::Tensor& in, const vector<U>& input, const vector<U>& weights, U blocks, U step, U x, U y, U oc)
{
    I sum = 0;
    for (U tap = 0; tap < 9; tap++)
        for (U cb = 0; cb < blocks; cb++)
        {
            const U px = step * x + tap % 3, py = step * y + tap / 3;
            for (U d = 0; d < 4 && py < in.rows && px < in.padded; d++)
                sum += I(Dot(input[((cb * in.rows + py) * in.padded + px) * 4 + d], weights[((oc / 16 * 9 + tap) * blocks + cb) * 64 + oc % 16 * 4 + d]));
        }
    return sum;
}

void FlowNet(const Target& target, bool wide, U layer, U W, U H)
{
    const U channels = wide ? 224 : 64, blocks = layer == 1 ? channels / 32 : channels / 16, step = layer == 1 ? 2 : 1;
    const string what = string(target.name) + (wide ? " coarse " : " refinement ") + to_string(layer) + " " + to_string(W) + "x" + to_string(H);
    Buffers b{ {}, mt19937(W + channels + layer) };
    b.memory.buffers.reserve(12);
    const auto in = Sized(VaIn, step * W - (step == 2 ? W & 1 : 0), step * H - (step == 2 ? H & 1 : 0), layer == 1 ? wide ? 128 : 32 : channels, 2);
    const auto out = Sized(VaOut, W, H, channels, 2);
    auto &input = AddTensor(b, in), &weights = Add(b, VaWt, channels * blocks * 9 * 16), &params = Add(b, VaP, channels * 8), &output = Add(b, VaOut, U(out.memory.bytes));
    const U posScale = wide ? layer == 1 ? 420 : 300 : 560;
    const I limit = 1 << 20;
    Params(params, b.random, channels, 30000);
    const auto pass = FlowConv(target, layer, in, out, { VaWt, weights.size() * 4 }, { VaP, params.size() * 4 }, posScale, Shifts, limit);
    auto expected = output;
    Run(target, pass, b, {}, what);
    for (U oc = 0; oc < channels; oc++)
        for (U y = 0; y < H; y++)
            for (U x = 0; x < W; x++)
                Put(expected, At(out, x + 1, y + 1, oc), oc % 4, U(Requant(ConvSum(in, input, weights, blocks, step, x, y, oc), params, oc, posScale, Shifts, limit)));
    Compare(output, expected, what, pass);
}

// PortCoarse.hlsl's 6468: two channels of a texture and t, at stride 2
void CoarseFirst(const Target& target, U W, U H)
{
    const string what = string(target.name) + " coarse 0 " + to_string(W) + "x" + to_string(H);
    Buffers b{ {}, mt19937(W) };
    b.memory.buffers.reserve(12);
    const U IW = 2 * W - 1, IH = 2 * H;
    Textures = { { IW, IH, vector<U>(IW * IH * 4) } };
    for (auto& x : Textures[0].data) x = U(I(b.random() % 256) - 128);
    const auto out = Sized(VaOut, W, H, 128, 2);
    auto &weights = Add(b, VaWt, 128 * 9 * 4), &params = Add(b, VaP, 128 * 8), &output = Add(b, VaOut, U(out.memory.bytes));
    Params(params, b.random, 128, 4000);
    const U c[12]{ W, H, out.padded, 6000, Shifts, IW, IH, 1, 0, 77, 1 << 17, 0 };
    const auto pass = CoarseIn(target, c, { VaWt, weights.size() * 4 }, { VaP, params.size() * 4 }, out.memory);
    auto expected = output;
    Run(target, pass, b, { { 1, TextureView(0) } }, what);
    for (U oc = 0; oc < 128; oc++)
        for (U y = 0; y < H; y++)
            for (U x = 0; x < W; x++)
            {
                I sum = 0;
                for (U tap = 0; tap < 9; tap++)
                {
                    const I px = I(2 * x + tap % 3) - I(c[7]) - 1 + 0, py = I(2 * y + tap / 3) - I(c[8]) - 1;
                    U v = 0;
                    if (px >= 0 && py >= 0 && U(px) < IW && U(py) < IH)
                        v = (Textures[0].data[(py * IW + px) * 4] & 255) | (Textures[0].data[(py * IW + px) * 4 + 1] & 255) << 8 | (c[9] & 255) << 16;
                    sum += I(Dot(v, weights[oc * 9 + tap]));
                }
                Put(expected, At(out, x + 1, y + 1, oc), oc % 4, U(Requant(sum, params, oc, c[3], c[4], I(c[10]))));
            }
    Compare(output, expected, what, pass);
}

// PortRefine.hlsl's 16432: 2 feature bytes, 5 half floats of the flow and t, at stride 2
float Half(U h) { const U e = h >> 10 & 31, m = h & 1023; const float f = e ? ldexp(float(m | 1024), int(e) - 25) : ldexp(float(m), -24); return h >> 15 & 1 ? -f : f; }
U ToHalf(I v) { if (!v) return 0; const U s = v < 0 ? 0x8000 : 0, a = U(abs(v)), e = 31 - countl_zero(a); return s | (e + 15) << 10 | ((a << 10 >> e) & 1023); }
void RefineFirst(const Target& target, U W, U H)
{
    const string what = string(target.name) + " refinement 0 " + to_string(W) + "x" + to_string(H);
    Buffers b{ {}, mt19937(W) };
    b.memory.buffers.reserve(12);
    const U IW = 2 * W, IH = 2 * H, pitch = IW + 3, halves = 6;
    const auto out = Sized(VaOut, W, H, 32, 2);
    auto &flow = Add(b, VaExtra, (IH + 2) * pitch * halves * 2 + 64), &features = Add(b, VaSkip, (IH + 2) * pitch * 4);
    for (auto& x : flow) x = ToHalf(I(b.random() % 300) - 150) | ToHalf(I(b.random() % 300) - 150) << 16;
    auto &weights = Add(b, VaWt, 32 * 20 * 4 + 16), &params = Add(b, VaP, 32 * 8), &output = Add(b, VaOut, U(out.memory.bytes));
    Params(params, b.random, 32, 4000);
    const U c[16]{ pitch, 0, IW, IH, W, H, 0, 0, halves, 5000, Shifts, 0x91, out.padded, (W + 15) / 16 };
    const auto pass = RefineIn(target, c, { VaWt, weights.size() * 4 }, { VaP, params.size() * 4 }, out.memory);
    auto expected = output;
    Run(target, pass, b, { { 1, BufferView(target, VaExtra, U(flow.size() * 4)) }, { 2, BufferView(target, VaSkip, U(features.size() * 4)) } }, what);
    for (U oc = 0; oc < 32; oc++)
        for (U y = 0; y < H; y++)
            for (U x = 0; x < W; x++)
            {
                I sum = 0;
                for (U tap = 0; tap < 9; tap++)
                {
                    const I px = I(2 * x + tap % 3) - 1, py = I(2 * y + tap / 3);
                    if (px < 0 || U(px) >= IW || py < 1 || U(py) > IH) continue;
                    const U at = py * pitch + px;
                    U bytes[8]{ features[at] & 255, features[at] >> 8 & 255 };
                    for (U i = 0; i < 5; i++) bytes[2 + i] = U(I(clamp(Half(flow[(at * halves + i) / 2] >> (16 * ((at * halves + i) % 2)) & 0xFFFF), -128.0f, 127.0f)));
                    bytes[7] = c[11];
                    for (U i = 0; i < 8; i++) sum += I(int8_t(bytes[i])) * I(int8_t(weights[oc * 20 + tap * 2 + i / 4] >> (8 * (i % 4))));
                }
                Put(expected, At(out, x + 1, y + 1, oc), oc % 4, U(Requant(sum, params, oc, c[9], c[10], 131072)));
            }
    Compare(output, expected, what, pass);
}

// 6972: 224 channels -> a 2x2 cell of five bytes per pixel
void CoarseLast(const Target& target, U W, U H)
{
    const string what = string(target.name) + " coarse head " + to_string(W) + "x" + to_string(H);
    Buffers b{ {}, mt19937(W) };
    b.memory.buffers.reserve(12);
    const auto last = Sized(VaIn, W, H, 224, 2), first = Sized(VaSkip, W, H, 224, 2);
    auto &l = AddTensor(b, last), &f = AddTensor(b, first), &weights = Add(b, VaWt, 20 * 56 * 4), &bias = Add(b, VaP, 5 * 16);
    for (auto& x : bias) x = U(I(b.random() % 40000) - 20000);
    auto& output = Add(b, VaOut, 2 * W * 2 * H * 8 + 256);
    const U c[12]{ W, H, 2 * W, 900, 20, last.padded, first.padded, 1 << 20 };
    const auto pass = CoarseHead(target, c, last.memory, first.memory, { VaWt, weights.size() * 4 }, { VaP, bias.size() * 4 });
    auto expected = output;
    Run(target, pass, b, { { 4, BufferView(target, VaOut, U(output.size() * 4)) } }, what);
    for (U y = 0; y < H; y++)
        for (U x = 0; x < W; x++)
            for (U sub = 0; sub < 4; sub++)
            {
                const U at = (2 * y + sub / 2) * c[2] + 2 * x + sub % 2;
                expected[2 * at] = expected[2 * at + 1] = 0;
                for (U j = 0; j < 5; j++)
                {
                    I sum = 0;
                    for (U ch = 0; ch < 224; ch++)
                        sum += (ByteAt(last, l, x + 1, y + 1, ch) + ByteAt(first, f, x + 1, y + 1, ch)) * I(int8_t(weights[(j * 4 + sub) * 56 + ch / 4] >> (8 * (ch % 4))));
                    sum = clamp(sum + I(bias[4 * j + sub]), -I(c[7]), I(c[7]) - 1);
                    Put(expected, 2 * at + j / 4, j % 4, U(clamp(Scaled(sum, c[3], c[4]), -128, 127)));
                }
            }
    Compare(output, expected, what, pass);
}

// 5860 on its own or with layer 7 (fused)
void RefineLast(const Target& target, U W, U H, bool fused, bool keep)
{
    const string what = string(target.name) + (fused ? keep ? " refinement 7 kept, head " : " refinement 7, head " : " refinement head ") + to_string(W) + "x" + to_string(H);
    Buffers b{ {}, mt19937(W) };
    b.memory.buffers.reserve(14);
    const auto in = Sized(VaIn, W, H, 64, 2), last = Sized(VaExtra, W, H, 64, 2), first = Sized(VaSkip, W, H, 64, 2);
    auto &input = AddTensor(b, in), &l = AddTensor(b, last), &f = AddTensor(b, first), &weights = Add(b, VaWt, 64 * 4 * 9 * 16), &params = Add(b, VaP, 64 * 8);
    Params(params, b.random, 64, 30000);
    constexpr uint64_t VaHead = 0x6'0000'0000, VaBias = 0x6'8000'0000;
    auto &filters = Add(b, VaHead, 16 * 20 * 4), &bias = Add(b, VaBias, 4 * 16);
    for (auto& x : bias) x = U(I(b.random() % 40000) - 20000);
    auto& output = Add(b, VaOut, 2 * W * 2 * H * 4 + 256);
    U c[16]{ 0, 0, 2 * W, 0, 0, 2 * H, 0, 1100, 18 };
    c[12] = last.padded, c[13] = first.padded, c[14] = H, c[15] = W | (H + 3) << 16;
    if (!Fuses(in, c, W, H + 3) || Fuses(in, c, W + 8, H + 3)) Fail("grids");
    const U posScale = 560;
    const auto pass = fused ? RefineFused(target, in, first, last, keep, { VaWt, weights.size() * 4 }, { VaP, params.size() * 4 }, posScale, Shifts, 1 << 20, c) :
        RefineHead(target, c, last.memory, first.memory);
    auto expected = output, middle = l;
    if (fused)
        for (U oc = 0; oc < 64; oc++)
            for (U y = 0; y < H; y++)
                for (U x = 0; x < W; x++)
                    Put(middle, At(last, x + 1, y + 1, oc), oc % 4, U(Requant(ConvSum(in, input, weights, 4, 1, x, y, oc), params, oc, posScale, Shifts, 1 << 20)));
    const auto kept = l, source = input;
    Run(target, pass, b, { { 1, BufferView(target, VaHead, U(filters.size() * 4)) }, { 2, BufferView(target, VaBias, U(bias.size() * 4)) },
        { 4, BufferView(target, VaOut, U(output.size() * 4)) } }, what);
    for (U y = 0; y < H; y++)
        for (U x = 0; x < W; x++)
            for (U sub = 0; sub < 4; sub++)
                for (U j = 0; j < 4; j++)
                {
                    // The kernel's cells have output channel j * 4 + sub in byte j of cell sub
                    I sum = 0;
                    const U o = j * 4 + sub;
                    for (U ch = 0; ch < 64; ch++)
                        sum += (ByteAt(last, middle, x + 1, y + 1, ch) + ByteAt(first, f, x + 1, y + 1, ch)) * I(int8_t(filters[ch / 4 * 20 + o] >> (8 * (ch % 4))));
                    sum = clamp(sum + I(bias[o]), -131072, 131071);
                    Put(expected, (2 * y + sub / 2) * c[2] + 2 * x + sub % 2, j, U(clamp(Scaled(sum, c[7], c[8]), -128, 127)));
                }
    Compare(output, expected, what, pass);
    if (l != (fused && keep ? middle : kept) || input != source) Fail("layer 7's output of " + what);
}

// full: the network's input width, by which the kernels are picked
void UNetAt(const Target& target, U layer, U full, U outW, U outH)
{
    const auto kernel = UNetKernel(target, layer, full);
    const string what = string(target.name) + " U-Net " + to_string(layer) + " kernel " + to_string(U(kernel)) + " " + to_string(outW) + "x" + to_string(outH);
    if (exchange(seen[what], true)) return;
    constexpr Kernel ups[]{ Kernel::Up5, Kernel::Up7, Kernel::Up9 };
    ::Shape s = Layers[layer];
    if (ranges::find(ups, kernel) != end(ups)) s.kind = 'u';
    Buffers b{ {}, mt19937(layer * 100 + outW) };
    b.memory.buffers.reserve(12);
    const bool pool = s.kind == 'p', first = layer == 0, tail = layer == UNetLast;
    const U inW = pool ? 2 * outW - (outW & 1) : s.kind == 'u' ? (outW + 1) / 2 : outW, inH = pool ? 2 * outH - (outH & 1) : s.kind == 'u' ? (outH + 1) / 2 : outH;
    const auto in = Sized(VaIn, inW, inH, s.in, 4), skip = Sized(VaSkip, outW, outH, s.in, 4), out = Sized(VaOut, outW, outH, s.out, 4);
    // The layers before an up layer, whose output isn't clamped at 0, are 4, 6, 8 and 10: all but the first of them have negative values
    auto &input = AddTensor(b, in, layer == 5), &skips = AddTensor(b, skip, true), &weights = Add(b, VaWt, s.out * s.in * 9), &params = Add(b, VaP, s.out * 8), &output = Add(b, VaOut, U(out.memory.bytes));
    uniform_real_distribution<float> scale(0.5f, 1.5f), bias(-20.0f, 60.0f);
    for (U i = 0; i < s.out; i++)
    {
        params[i] = bit_cast<U>(scale(b.random) * 60.0f / (5461.0f * sqrt(float(s.in * 9))));
        params[s.out + i] = bit_cast<U>(bias(b.random));
    }
    Textures.clear();
    auto plain = input; // what the layer reads, as a tensor: the first one's texture with 0x80 added, also outside
    if (first)
    {
        Textures.push_back({ inW, inH, vector<U>(inW * inH * 4) });
        for (auto& x : Textures[0].data) x = b.random();
        for (auto& x : plain) x = 0x80808080;
        for (U y = 0; y < inH; y++) for (U x = 0; x < inW; x++) for (U k = 0; k < 4; k++)
            plain[((y + 1) * in.padded + x + 1) * 4 + k] = Textures[0].data[(y * inW + x) * 4 + k] + 0x80808080u;
    }
    if (tail)
    {
        Textures = { { outW, outH, vector<U>(outW * outH * 4) }, { outW, outH, vector<U>(outW * outH * 4, 0x12345678) } };
        for (U y = 0; y < outH; y++) for (U x = 0; x < outW; x++) for (U k = 0; k < 4; k++)
            Textures[0].data[(y * outW + x) * 4 + k] = skips[((y + 1) * skip.padded + x + 1) * 4 + k];
    }
    Pass pass = tail ? UNetTail(target, full, 1, in, { VaWt, weights.size() * 4 }, { VaP, params.size() * 4 }) :
        UNetLayer(target, layer, full, 1, first ? nullptr : &in, s.kind == 'u' ? &skip : nullptr, out, { VaWt, weights.size() * 4 }, { VaP, params.size() * 4 });
    if (pass.kernel != kernel) Fail("kernel");
    if (tail) pass.words[0] = outW, pass.words[1] = outH, pass.x = Over(outW, 32), pass.y = Over(outH, 16);
    if (first) pass.words[4] = inW, pass.words[5] = inH;
    auto expected = tail ? vector<U>(outW * outH * 4) : output;
    vector<pair<U, View>> views;
    if (first) views = { { 1, TextureView(0) } };
    if (tail) views = { { 1, TextureView(0) }, { 4, TextureView(1) } };
    const auto source = input;
    Run(target, pass, b, views, what);
    const U convW = pool ? 2 * outW : outW, convH = pool ? 2 * outH : outH;
    const ::Tensor rin{ in.width, in.height, in.padded, in.rows, U(in.memory.bytes) }, rout{ outW, outH, out.padded, out.rows, 0 }, rskip{ outW, outH, skip.padded, skip.rows, U(skip.memory.bytes) };
    Reference r{ s, rin, rout, rskip, plain, weights, params, skips, convW, convH, {} };
    if (s.kind == 'u') r.Upsample();
    for (U oc = 0; oc < s.out; oc++)
        for (U y = 0; y < outH; y++)
            for (U x = 0; x < outW; x++)
                Put(expected, tail ? (y * outW + x) * 4 + oc / 4 : At(out, x + 1, y + 1, oc), oc % 4, r.Output(x, y, oc));
    if (input != source) Fail("the input of " + what);
    Compare(tail ? Textures[1].data : output, expected, what, pass);
}

int main(int argc, char** argv)
{
    for (const U pci : { 0x744cu, 0x747eu, 0x7480u, 0x15bfu, 0x7590u, 0x7550u })
    {
        const auto target = Select(0x10020000 | pci);
        const bool gfx12 = target.matrices == Matrices::Rdna4;
        if (argc > 1 && U(atoi(argv[1])) != target.machine) continue;
        Cpu = target.name;
        LastWord = target.Format();
        More = [=](Op& op) { return MoreOps(op, gfx12); };
        // GFX12 has the group's and the subgroup's numbers in ttmp registers. GFX11's follow the 16 registers of the metadata
        Start = [=](Wave& w, U wave, U gx, U gy)
            {
                copy_n(tables, 4, w.s + 2);
                w.s[6] = U(VaSpill);
                if (!gfx12)
                {
                    w.s[18] = GroupZ;
                    w.s[19] = 0x80000000 | wave << 20; // TG_SIZE has the subgroup's number there on GFX11
                    return;
                }
                for (U i = 16; i < 20; i++) w.s[i] = 0xDEAD0000 + i;
                w.s[Ttmp0 + 9] = gx, w.s[Ttmp0 + 7] = gy | GroupZ << 16, w.s[Ttmp0 + 8] = wave << 25;
            };
        CoarseFirst(target, 19, 6), CoarseFirst(target, 16, 4);
        RefineFirst(target, 19, 6), RefineFirst(target, 32, 4);
        CoarseLast(target, 13, 5);
        for (const auto& [w, h] : { pair<U, U>{ 37, 5 }, { 64, 4 }, { 30, 11 } })
        {
            for (U layer = 1; layer < 3; layer++) FlowNet(target, true, layer, w, h), FlowNet(target, false, layer, w, h);
            RefineLast(target, w, h, false, false), RefineLast(target, w, h, true, false), RefineLast(target, w, h, true, true);
        }
        for (const U full : { 1280u, 1920u })
            for (U layer = 0; layer < UNetLayerCount; layer++)
                for (const auto& [w, h] : { pair<U, U>{ 37, 11 }, { 64, 16 }, { 5, 3 }, { 100, 50 } })
                    UNetAt(target, layer, full, w, h);
        for (const auto& o : Objects)
            if (o.machine == target.machine && !ran[{ o.kernel, o.machine }]) Fail("an object that nothing ran, number " + to_string(o.number));
        printf("%s: every kernel writes the same bytes\n", target.name), fflush(stdout);
    }
    printf("PASS %u runs, %llu output bytes, %.0f%% of them not clamped.\n", runs, (unsigned long long)compared, 100.0 * varied / compared);
}
