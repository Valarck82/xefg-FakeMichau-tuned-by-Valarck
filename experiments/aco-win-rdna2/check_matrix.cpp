// Runs the native matrix objects for RDNA 3 and 4 (src/aco/MatrixObjects.h) on check_unet.cpp's emulator, with the instructions of GFX11 and
// GFX12 that they use, and compares every output byte with the layer computed in plain C++: each layer of each network and size class as
// src/aco/Matrix.h picks it. As there, the whole object runs, with its argument table, descriptors, guards and grid. The matrix
// multiply-add has the register layouts that Mesa's radv_nir_lower_cooperative_matrix.c gives for each generation. What only hardware shows
// isn't checked: waits and hazards, the driver's import, speed.
// C++23, clang's llvm-objdump. usage: check_matrix [machine, all without it: 65 70 71 68 72 78]
#define CHECK_MATRIX
#include "check_unet.cpp"
#include "../../src/aco/Matrix.h"
#include <utility>
using namespace Aco22;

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
                if (s > 7 && s != 12) Fail("selection of " + o.text);
                x |= s == 12 ? 0 : U(from >> (8 * s) & 255) << (8 * i);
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
    const auto scalar = [](auto f) { return [f](Wave& w, const Op& o) { Scalar(w, o.args[0], f(Read(w, o.args[1], 0), o.args.size() > 2 ? Read(w, o.args[2], 0) : 0)); }; };
    if (n == "s_bfm_b32") return scalar([](U a, U b) { return ((1u << (a & 31)) - 1) << (b & 31); });
    if (n == "s_mul_f32") return scalar([](U a, U b) { return B(Fl(a) * Fl(b)); });
    if (n == "v_s_rcp_f32") return scalar([](U a, U) { return B(1.0f / Fl(a)); });
    if (n == "s_cvt_f32_u32") return scalar([](U a, U) { return B(float(a)); });
    if (n == "s_cvt_u32_f32") return scalar([](U a, U) { return ToInt<U>(a); });
    if (n == "s_cmpk_gt_u32") return [](Wave& w, const Op& o) { w.scc = Read(w, o.args[0], 0) > (Read(w, o.args[1], 0) & 0xFFFF); };
    return nullptr;
}

vector<Op> DecodeMatrix(const Binary& object)
{
    const string file = "/tmp/check_matrix_" + to_string(getpid()) + ".elf";
    FILE* f = fopen(file.c_str(), "wb");
    if (!f || fwrite(object.bytes, 1, object.size, f) != object.size || fclose(f)) Fail("writing " + file);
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
            const auto& n = op.name;
            if (n.starts_with("s_wait") || n == "s_delay_alu" || n == "s_clause" || n == "s_nop" || n == "s_sendmsg") return op;
            while (!rest.empty())
            {
                const auto comma = rest.find(", ");
                string part = rest.substr(0, comma);
                rest = comma == string::npos ? "" : rest.substr(comma + 2);
                const auto end = part.find(' ');
                string mods = end == string::npos ? "" : part.substr(end + 1);
                const string operand = part.substr(0, end);
                op.args.push_back(operand.starts_with("ttmp") ? Operand{ Operand::Scalar, Ttmp0 + U(stoul(operand.substr(4))) } :
                    operand == "src_scc" ? Operand{ Operand::Scalar, Scc } : Parse(operand, text));
                while (!mods.empty())
                {
                    const auto next = mods.find(' ');
                    const string m = mods.substr(0, next);
                    mods = next == string::npos ? "" : mods.substr(next + 1);
                    static const vector<string> known{ "offset", "offset0", "offset1", "offen", "op_sel", "neg_lo", "quad_perm", "row_mask", "bank_mask", "bound_ctrl", "fi" };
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

struct Buffers { Memory memory; mt19937 random; };
constexpr uint64_t VaIn = 0x8001'2340'0000, VaWt = 0x12'fff0'0000, VaP = 0x7ff'0001'0000, VaOut = 0x9'8765'0000, VaSkip = 0x4'0000'0000, VaTable = 0x2345'9234'0000;

vector<U>& Add(Buffers& b, uint64_t va, U bytes)
{
    b.memory.buffers.push_back({ va, vector<U>(bytes / 4) });
    for (auto& x : b.memory.buffers.back().data) x = b.random();
    return b.memory.buffers.back().data;
}

U runs = 0;
uint64_t compared = 0, varied = 0;
map<string, bool> seen;

// The object over the whole grid, after the runs that its guards have to stop
void Run(const Target& target, const Grid& grid, const Table& table, vector<U>& words, const vector<U>& output, Buffers& b, const string& what)
{
    static map<pair<const void*, unsigned>, Program> programs;
    auto& program = programs[{ grid.image, target.machine }];
    if (program.ops.empty())
    {
        Binary object;
        if (!object.Load(*grid.image, target.machine) || object.bytes[48] != target.machine) Fail("object of " + what);
        object.Bind(VaTable);
        const string bytes(reinterpret_cast<const char*>(object.bytes), object.size);
        const auto field = [&](const string& name)
            {
                const auto* p = object.bytes + bytes.find(name) + name.size();
                return *p < 128 ? U(*p) : *p == 0xCC ? U(p[1]) : *p == 0xCD ? U(p[1]) << 8 | p[2] : (Fail("metadata"), 0u);
            };
        program = { DecodeMatrix(object), grid.threads, field(".vgpr_count"), field(".lds_size") };
    }
    copy_n(table.words, 48, words.begin());
    const auto before = output;
    Group(program, b.memory, grid.x, 0, b.random);
    Group(program, b.memory, 0, grid.y, b.random);
    for (U i = 13; i < 16; i++)
    {
        words[i] ^= 1;
        Group(program, b.memory, 0, 0, b.random);
        words[i] ^= 1;
    }
    if (output != before) Fail("a guard of " + what);
    for (U y = 0; y < grid.y; y++)
        for (U x = 0; x < grid.x; x++)
            Group(program, b.memory, x, y, b.random);
}

void Compare(const vector<U>& output, const vector<U>& expected, const string& what, const Grid& grid)
{
    U different = 0;
    for (size_t i = 0; i < output.size(); i++) different += output[i] != expected[i];
    if (getenv("SHOW")) for (size_t i = 0, n = 0; i < output.size() && n < 12; i++) if (output[i] != expected[i]) n++, printf("%zu: %08x for %08x\n", i, output[i], expected[i]);
    if (different) Fail(what + ": " + to_string(different) + " words differ");
    printf("%s: the same bytes, %u x %u groups of %u\n", what.c_str(), grid.x, grid.y, grid.threads);
    fflush(stdout);
    runs++;
}

void Put(vector<U>& expected, U dword, U k, U b)
{
    auto& e = expected[dword];
    e = (e & ~(0xFFu << (8 * k))) | b << (8 * k);
    compared++, varied += b != 0 && b != 127 && b != 0x80;
}

// PortConv.comp's math, 3x3 at stride 1
void Flow3(const Target& target, bool wide, U sizeClass, U W, U H)
{
    const auto kernel = MatrixConv(target.matrices, wide, sizeClass);
    const U channels = wide ? 224 : 64, blocks = channels / 16, unitsX = MatrixUnitsX(kernel, W);
    const auto grid = MatrixGrid(target, kernel, uint64_t(unitsX) * H, Flow::Matrix);
    if (!grid.image || grid.y != blocks / kernel.NT) Fail("no object of a flow net's");
    Buffers b{ {}, mt19937(W + channels + sizeClass) };
    b.memory.buffers.reserve(6);
    const U WP = (W + 15) / 16 * 16 + 18, rows = H + 2, bytes = blocks * rows * WP * 16 + 4096;
    auto &input = Add(b, VaIn, bytes), &weights = Add(b, VaWt, channels * blocks * 9 * 16), &params = Add(b, VaP, channels * 8), &output = Add(b, VaOut, bytes), &words = Add(b, VaTable, 4096);
    const U shifts = 20 | 19 << 8, posScale = wide ? 300 : 560;
    for (U i = 0; i < channels; i++) params[2 * i] = U(I(b.random() % 60000) - 30000), params[2 * i + 1] = U(I(b.random() % 200) - 60);
    const U clampV = 1u << 20, kc[12]{ W, H, WP, posScale, shifts, unitsX, H, WP, clampV };
    Table table;
    table.format = target.Format();
    UNetWords(table, kc, grid.spatial);
    if (!table.Add(1, VaIn, bytes) || !table.Add(2, VaWt, weights.size() * 4) || !table.Add(3, VaP, params.size() * 4) || !table.Add(4, VaOut, bytes)) Fail("table");
    const string what = string(target.name) + " " + (wide ? "coarse" : "refinement") + " class " + to_string(sizeClass) + " " + to_string(W) + "x" + to_string(H);
    auto expected = output;
    Run(target, grid, table, words, output, b, what);
    for (U oc = 0; oc < channels; oc++)
        for (U y = 0; y < H; y++)
            for (U x = 0; x < W; x++)
            {
                I sum = I(params[2 * oc]);
                for (U tap = 0; tap < 9; tap++)
                    for (U cb = 0; cb < blocks; cb++)
                        for (U d = 0; d < 4; d++)
                            sum += I(Dot(input[((cb * rows + y + tap / 3) * WP + x + tap % 3) * 4 + d], weights[((oc / 16 * 9 + tap) * blocks + cb) * 64 + oc % 16 * 4 + d]));
                const I v = clamp(sum, -I(clampV), I(clampV) - 1), neg = I(params[2 * oc + 1]);
                const I r = ((I(posScale) * max(v, 0) + (1 << 19)) >> 20) + ((min(v, 0) * neg + (1 << 18)) >> 19);
                Put(expected, ((oc / 16 * rows + y + 1) * WP + x + 1) * 4 + oc % 16 / 4, oc % 4, U(clamp(r, -128, 127)) & 0xFF);
            }
    Compare(output, expected, what, grid);
}

void UNet(const Target& target, U layer, U sizeClass, U outW, U outH)
{
    const auto kernel = MatrixUNet(target.matrices, layer, sizeClass, sizeClass, true);
    Shape s = Layers[layer];
    if (s.kind == 'u' && !kernel.fused) s.kind = 'c'; // the input that the up pass has made
    if (kernel.fused && s.kind != 'u') Fail("variant");
    const auto units = UNetMatrixUnits(kernel, s.kind == 'p', outW, outH);
    const auto grid = MatrixGrid(target, kernel, uint64_t(units.x) * units.y);
    if (!grid.image || grid.y != s.out / 16 / kernel.NT) Fail("no object of layer " + to_string(layer));
    const string what = string(target.name) + " U-Net layer " + to_string(layer) + " class " + to_string(sizeClass) + " " + to_string(outW) + "x" + to_string(outH);
    if (exchange(seen[to_string(target.machine) + " " + to_string(uintptr_t(kernel.blob)) + " " + to_string(outW) + " " + to_string(s.lo)], true)) return;
    Buffers b{ {}, mt19937(layer * 100 + sizeClass * 10 + outW) };
    b.memory.buffers.reserve(6);
    const U convW = s.kind == 'p' ? 2 * outW : outW, convH = s.kind == 'p' ? 2 * outH : outH;
    const Tensor out = Sized(outW, outH, s.out), skip = Sized(outW, outH, s.in);
    const Tensor in = s.kind == 'p' ? Sized(convW - (outW & 1), convH - (outH & 1), s.in) :
        s.kind == 'u' ? Sized((outW + 1) / 2, (outH + 1) / 2, s.in) : Sized(outW, outH, s.in);
    auto &input = Add(b, VaIn, in.bytes), &weights = Add(b, VaWt, s.out * s.in * 9), &params = Add(b, VaP, (s.out * 8 + 4095) / 4096 * 4096), &output = Add(b, VaOut, out.bytes), &skips = Add(b, VaSkip, skip.bytes), &words = Add(b, VaTable, 4096);
    uniform_real_distribution<float> scale(0.5f, 1.5f), bias(-20.0f, 60.0f);
    for (U i = 0; i < s.out; i++)
    {
        params[i] = bit_cast<U>(scale(b.random) * 60.0f / (5461.0f * sqrt(float(s.in * 9))));
        params[s.out + i] = bit_cast<U>(bias(b.random));
    }
    const U kc[12]{ convW, convH, out.padded, units.x, in.rows, in.padded, outW, outH, out.rows, units.y, s.kind == 'u' ? skip.padded : 0, s.kind == 'u' ? skip.rows : 0 };
    Table table;
    table.format = target.Format();
    UNetWords(table, kc, grid.spatial);
    if (!table.Add(1, VaIn, in.bytes) || !table.Add(2, VaWt, weights.size() * 4) || !table.Add(3, VaP, params.size() * 4) ||
        !table.Add(4, VaP + s.out * 4, params.size() * 4 - s.out * 4) || !table.Add(5, VaOut, out.bytes) || (s.kind == 'u' && !table.Add(6, VaSkip, skip.bytes)))
        Fail("table");
    auto expected = output;
    Run(target, grid, table, words, output, b, what);
    Reference r{ s, in, out, skip, input, weights, params, skips, convW, convH, {} };
    if (s.kind == 'u') r.Upsample();
    for (U oc = 0; oc < s.out; oc++)
        for (U y = 0; y < outH; y++)
            for (U x = 0; x < outW; x++)
                Put(expected, ((oc / 16 * out.rows + y + 1) * out.padded + x + 1) * 4 + oc % 16 / 4, oc % 4, r.Output(x, y, oc));
    Compare(output, expected, what, grid);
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
        // GFX12 has the group's and the subgroup's numbers in ttmp registers, s16 .. s19 are left with any value
        Start = [=](Wave& w, U wave, U gx, U gy)
            {
                if (!gfx12)
                {
                    w.s[19] = 0x80000000 | wave << 20; // TG_SIZE has the subgroup's number there on GFX11
                    return;
                }
                for (U i = 16; i < 20; i++) w.s[i] = 0xDEAD0000 + i;
                w.s[Ttmp0 + 9] = gx, w.s[Ttmp0 + 7] = gy, w.s[Ttmp0 + 8] = wave << 25;
            };
        for (U sizeClass = 0; sizeClass < 3; sizeClass++)
        {
            for (const bool wide : { true, false })
            {
                Flow3(target, wide, sizeClass, 37, 5);
                Flow3(target, wide, sizeClass, 64, 4);
            }
            for (U layer = 0; layer < UNetLayerCount; layer++)
                for (const auto& [w, h] : { pair<U, U>{ 37, 11 }, { 64, 16 }, { 5, 3 } })
                    UNet(target, layer, sizeClass, w, h);
        }
    }
    printf("PASS %u runs, %llu output bytes, %.0f%% of them not clamped.\n", runs, (unsigned long long)compared, 100.0 * varied / compared);
}
