// Runs the native U-Net objects (src/aco/UNetObjects.h) on an emulator of the RDNA 2 instructions they use and compares
// every output byte with the layer computed in plain C++. The whole object runs, bound as the plugin binds it, from its
// first instruction: the argument table, the descriptors, the guards and the grid are part of what's checked. Also: no
// access outside a buffer other than the reads that the descriptors' bounds take, no misaligned one, no output outside
// the buffer. It can't check what only hardware shows: waits, the driver's import, speed.
// C++20, clang's llvm-objdump. usage: check_unet [layer] [target 0..6]
#include "../../src/aco/UNet.h"
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>
#include <unistd.h>
using namespace std;
using U = uint32_t;
using I = int32_t;

[[noreturn]] void Fail(const string& what)
{
    fprintf(stderr, "FAIL %s\n", what.c_str());
    exit(1);
}

constexpr U Lanes = 32, Vcc = 106, M0 = 124, Null = 125, Exec = 126;
using Lane = array<U, Lanes>;

struct Buffer { uint64_t va; vector<U> data; };
struct Memory
{
    vector<Buffer> buffers;
    unsigned outside = 0; // reads past a descriptor's end, which give 0
    U* At(uint64_t va, U dwords)
    {
        for (auto& b : buffers)
            if (va >= b.va && va + dwords * 4ull <= b.va + b.data.size() * 4ull)
                return va & 3 ? nullptr : &b.data[(va - b.va) / 4];
        return nullptr;
    }
};

struct Operand { enum Kind { Scalar, Vector, Constant } kind = Constant; U value = 0, count = 1; bool sext = false, neg = false, abs = false; };
struct Op
{
    string name, text;
    vector<Operand> args;
    map<string, string> mods;
    U address = 0;
    int target = -1; // of a branch, the op's index
    function<void(struct Wave&, const Op&)> run;
};

// What check_overclockers.cpp has for other GPUs: more instructions, a descriptor's last word, the registers that a wave starts with
function<function<void(struct Wave&, const Op&)>(Op&)> More;
function<void(struct Wave&, U wave, U gx, U gy)> Start;
U LastWord = 0x31016FAC;
string Cpu = "gfx1031";

struct Wave
{
    U s[128]{};
    vector<Lane> v;
    bool scc = false, done = false, waiting = false;
    size_t pc = 0;
    Memory* memory = nullptr;
    vector<U>* lds = nullptr;
};

U Mod(const Op& op, const char* name, U otherwise = 0)
{
    const auto it = op.mods.find(name);
    return it == op.mods.end() ? otherwise : U(stoul(it->second, nullptr, 0));
}

U Read(const Wave& w, const Operand& o, U lane, U part = 0)
{
    U x = o.kind == Operand::Vector ? w.v.at(o.value + part)[lane] : o.kind == Operand::Scalar ?
        (o.value + part == Null ? 0 : w.s[o.value + part]) : part ? (I(o.value) < 0 && o.value > 0xFFFFFF00u ? ~0u : 0) : o.value;
    if (o.abs) x &= 0x7FFFFFFF;
    if (o.neg) x ^= 0x80000000;
    return x;
}

float F(U x) { return bit_cast<float>(x); }
// The mode of the objects: denormals of 32-bit floats are 0
U B(float x) { return fpclassify(x) == FP_SUBNORMAL ? bit_cast<U>(copysign(0.0f, x)) : bit_cast<U>(x); }
float Fl(U x) { return F(B(F(x))); }

U Select(U x, const string& sel, bool sext)
{
    if (sel == "DWORD") return x;
    const U n = sel.back() - '0';
    if (sel.starts_with("BYTE_")) return sext ? U(I(int8_t(x >> (8 * n)))) : x >> (8 * n) & 0xFF;
    if (sel.starts_with("WORD_")) return sext ? U(I(int16_t(x >> (16 * n)))) : x >> (16 * n) & 0xFFFF;
    Fail("selection " + sel);
}

U Dot(U a, U b)
{
    I sum = 0;
    for (U i = 0; i < 4; i++)
        sum += I(int8_t(a >> (8 * i))) * I(int8_t(b >> (8 * i)));
    return U(sum);
}

template <class T> T ToInt(U x)
{
    const float f = Fl(x);
    if (isnan(f)) return 0;
    return T(clamp(trunc(double(f)), double(numeric_limits<T>::min()), double(numeric_limits<T>::max())));
}

// A vector instruction from its inputs' values
using Fn = U (*)(U, U, U);
const map<string, pair<U, Fn>> Vector{
    { "v_mov_b32", { 1, [](U a, U, U) { return a; } } },
    { "v_add_nc_u32", { 2, [](U a, U b, U) { return a + b; } } },
    { "v_sub_nc_u32", { 2, [](U a, U b, U) { return a - b; } } },
    { "v_subrev_nc_u32", { 2, [](U a, U b, U) { return b - a; } } },
    { "v_add3_u32", { 3, [](U a, U b, U c) { return a + b + c; } } },
    { "v_add_lshl_u32", { 3, [](U a, U b, U c) { return (a + b) << (c & 31); } } },
    { "v_lshl_add_u32", { 3, [](U a, U b, U c) { return (a << (b & 31)) + c; } } },
    { "v_lshl_or_b32", { 3, [](U a, U b, U c) { return (a << (b & 31)) | c; } } },
    { "v_or3_b32", { 3, [](U a, U b, U c) { return a | b | c; } } },
    { "v_and_b32", { 2, [](U a, U b, U) { return a & b; } } },
    { "v_or_b32", { 2, [](U a, U b, U) { return a | b; } } },
    { "v_xor_b32", { 2, [](U a, U b, U) { return a ^ b; } } },
    { "v_lshlrev_b32", { 2, [](U a, U b, U) { return b << (a & 31); } } },
    { "v_lshrrev_b32", { 2, [](U a, U b, U) { return b >> (a & 31); } } },
    { "v_ashrrev_i32", { 2, [](U a, U b, U) { return U(I(b) >> (a & 31)); } } },
    { "v_bfe_u32", { 3, [](U a, U b, U c) { return c & 31 ? a >> (b & 31) & ((1u << (c & 31)) - 1) : 0; } } },
    { "v_mul_lo_u32", { 2, [](U a, U b, U) { return a * b; } } },
    { "v_mul_hi_u32", { 2, [](U a, U b, U) { return U(uint64_t(a) * b >> 32); } } },
    { "v_mul_u32_u24", { 2, [](U a, U b, U) { return (a & 0xFFFFFF) * (b & 0xFFFFFF); } } },
    { "v_mul_hi_u32_u24", { 2, [](U a, U b, U) { return U(uint64_t(a & 0xFFFFFF) * (b & 0xFFFFFF) >> 32); } } },
    { "v_min_i32", { 2, [](U a, U b, U) { return U(min(I(a), I(b))); } } },
    { "v_max_i32", { 2, [](U a, U b, U) { return U(max(I(a), I(b))); } } },
    { "v_min_u32", { 2, [](U a, U b, U) { return min(a, b); } } },
    { "v_max_u32", { 2, [](U a, U b, U) { return max(a, b); } } },
    { "v_max3_i32", { 3, [](U a, U b, U c) { return U(max({ I(a), I(b), I(c) })); } } },
    { "v_med3_i32", { 3, [](U a, U b, U c) { return U(max(min(I(a), I(b)), min(max(I(a), I(b)), I(c)))); } } },
    { "v_dot4_i32_i8", { 3, [](U a, U b, U c) { return Dot(a, b) + c; } } },
    { "v_cvt_f32_i32", { 1, [](U a, U, U) { return B(float(I(a))); } } },
    { "v_cvt_f32_u32", { 1, [](U a, U, U) { return B(float(a)); } } },
    { "v_cvt_i32_f32", { 1, [](U a, U, U) { return U(ToInt<I>(a)); } } },
    { "v_cvt_u32_f32", { 1, [](U a, U, U) { return ToInt<U>(a); } } },
    { "v_rcp_f32", { 1, [](U a, U, U) { return B(1.0f / Fl(a)); } } },
    { "v_mul_f32", { 2, [](U a, U b, U) { return B(Fl(a) * Fl(b)); } } },
    { "v_sub_f32", { 2, [](U a, U b, U) { return B(Fl(a) - Fl(b)); } } },
    { "v_max_f32", { 2, [](U a, U b, U) { return B(fmax(Fl(a), Fl(b))); } } },
    { "v_med3_f32", { 3, [](U a, U b, U c) { return B(fmax(fmin(Fl(a), Fl(b)), fmin(fmax(Fl(a), Fl(b)), Fl(c)))); } } },
    { "v_fma_f32", { 3, [](U a, U b, U c) { return B(fma(Fl(a), Fl(b), Fl(c))); } } },
    { "v_fmamk_f32", { 3, [](U a, U k, U c) { return B(fma(Fl(a), Fl(k), Fl(c))); } } },
};

// Of two 16-bit halves
const map<string, pair<U, Fn>> Packed{
    { "v_pk_add_u16", { 2, [](U a, U b, U) { return a + b; } } },
    { "v_pk_mad_u16", { 3, [](U a, U b, U c) { return a * b + c; } } },
    { "v_pk_ashrrev_i16", { 2, [](U a, U b, U) { return U(I(int16_t(b)) >> (a & 15)); } } },
    { "v_pk_lshrrev_b16", { 2, [](U a, U b, U) { return (b & 0xFFFF) >> (a & 15); } } },
    { "v_pk_min_i16", { 2, [](U a, U b, U) { return U(min(I(int16_t(a)), I(int16_t(b)))); } } },
    { "v_pk_max_i16", { 2, [](U a, U b, U) { return U(max(I(int16_t(a)), I(int16_t(b)))); } } },
};

const map<string, bool (*)(U, U)> Compares{
    { "gt_u32", [](U a, U b) { return a > b; } }, { "ge_u32", [](U a, U b) { return a >= b; } },
    { "lt_u32", [](U a, U b) { return a < b; } }, { "le_u32", [](U a, U b) { return a <= b; } },
    { "eq_u32", [](U a, U b) { return a == b; } }, { "ne_u32", [](U a, U b) { return a != b; } },
    { "gt_i32", [](U a, U b) { return I(a) > I(b); } }, { "ge_i32", [](U a, U b) { return I(a) >= I(b); } },
    { "lt_i32", [](U a, U b) { return I(a) < I(b); } }, { "le_i32", [](U a, U b) { return I(a) <= I(b); } },
    { "eq_i32", [](U a, U b) { return a == b; } },
};

void Scalar(Wave& w, const Operand& o, U x, U part = 0)
{
    if (o.kind != Operand::Scalar || o.value + part > 127) Fail("scalar output");
    if (o.value + part != Null) w.s[o.value + part] = x;
}

// A scalar instruction: the result and the condition it leaves
using ScalarFn = pair<U, bool> (*)(U, U, bool);
const map<string, ScalarFn> Scalars{
    { "s_add_u32", [](U a, U b, bool) { return pair{ a + b, a + b < a }; } },
    { "s_addc_u32", [](U a, U b, bool c) { const uint64_t x = uint64_t(a) + b + c; return pair{ U(x), x >> 32 != 0 }; } },
    { "s_add_i32", [](U a, U b, bool) { return pair{ a + b, bool((~(a ^ b) & (a ^ (a + b))) >> 31) }; } },
    { "s_sub_u32", [](U a, U b, bool) { return pair{ a - b, b > a }; } },
    { "s_sub_i32", [](U a, U b, bool) { return pair{ a - b, bool(((a ^ b) & (a ^ (a - b))) >> 31) }; } },
    { "s_and_b32", [](U a, U b, bool) { return pair{ a & b, (a & b) != 0 }; } },
    { "s_or_b32", [](U a, U b, bool) { return pair{ a | b, (a | b) != 0 }; } },
    { "s_xor_b32", [](U a, U b, bool) { return pair{ a ^ b, (a ^ b) != 0 }; } },
    { "s_andn2_b32", [](U a, U b, bool) { return pair{ a & ~b, (a & ~b) != 0 }; } },
    { "s_lshl_b32", [](U a, U b, bool) { return pair{ a << (b & 31), a << (b & 31) != 0 }; } },
    { "s_lshr_b32", [](U a, U b, bool) { return pair{ a >> (b & 31), a >> (b & 31) != 0 }; } },
    { "s_mul_i32", [](U a, U b, bool c) { return pair{ a * b, c }; } },
    { "s_mul_hi_u32", [](U a, U b, bool c) { return pair{ U(uint64_t(a) * b >> 32), c }; } },
    { "s_min_u32", [](U a, U b, bool) { return pair{ min(a, b), a < b }; } },
    { "s_max_u32", [](U a, U b, bool) { return pair{ max(a, b), a >= b }; } },
    { "s_cselect_b32", [](U a, U b, bool c) { return pair{ c ? a : b, c }; } },
    { "s_bfe_u32", [](U a, U b, bool) { const U n = b >> 16 & 127, x = n ? n < 32 ? a >> (b & 31) & ((1u << n) - 1) : a >> (b & 31) : 0; return pair{ x, x != 0 }; } },
    { "s_lshl1_add_u32", [](U a, U b, bool) { const uint64_t x = (uint64_t(a) << 1) + b; return pair{ U(x), x >> 32 != 0 }; } },
    { "s_lshl2_add_u32", [](U a, U b, bool) { const uint64_t x = (uint64_t(a) << 2) + b; return pair{ U(x), x >> 32 != 0 }; } },
    { "s_lshl3_add_u32", [](U a, U b, bool) { const uint64_t x = (uint64_t(a) << 3) + b; return pair{ U(x), x >> 32 != 0 }; } },
    { "s_lshl4_add_u32", [](U a, U b, bool) { const uint64_t x = (uint64_t(a) << 4) + b; return pair{ U(x), x >> 32 != 0 }; } },
};

U Dwords(const string& name)
{
    const auto at = name.find("dword");
    const auto x = name.find('x', at);
    return x == string::npos ? 1 : U(stoul(name.substr(x + 1)));
}

struct Descriptor { uint64_t va; U bytes; };
Descriptor Described(const Wave& w, const Op& op, const Operand& o)
{
    if (o.kind != Operand::Scalar || o.count != 4) Fail("descriptor of " + op.text);
    const U* d = w.s + o.value;
    // A raw buffer: no stride, no swizzle, bounds in bytes
    if (d[3] != LastWord || d[1] >> 16) Fail("not a descriptor in " + op.text);
    return { uint64_t(d[1]) << 32 | d[0], d[2] };
}

function<void(Wave&, const Op&)> Compile(Op& op)
{
    if (More) if (auto run = More(op)) return run;
    string n = op.name;
    const auto ends = [&](const char* e) { return n.ends_with(e); };
    const bool sdwa = ends("_sdwa");
    if (ends("_e32") || ends("_e64")) n.resize(n.size() - 4);
    if (sdwa) n.resize(n.size() - 5);
    if (n == "s_waitcnt" || n == "s_waitcnt_depctr" || n == "s_nop" || n == "s_clause" || n == "s_inst_prefetch" || n == "s_code_end")
        return [](Wave&, const Op&) {};
    if (n == "s_endpgm") return [](Wave& w, const Op&) { w.done = true; };
    if (n == "s_barrier") return [](Wave& w, const Op&) { w.waiting = true; };
    if (n == "s_branch") return [](Wave& w, const Op& o) { w.pc = o.target; };
    if (n == "s_cbranch_scc0") return [](Wave& w, const Op& o) { if (!w.scc) w.pc = o.target; };
    if (n == "s_cbranch_scc1") return [](Wave& w, const Op& o) { if (w.scc) w.pc = o.target; };
    if (n == "s_cbranch_execz") return [](Wave& w, const Op& o) { if (!w.s[Exec]) w.pc = o.target; };
    if (n == "s_cbranch_execnz") return [](Wave& w, const Op& o) { if (w.s[Exec]) w.pc = o.target; };
    if (n == "s_cbranch_vccz") return [](Wave& w, const Op& o) { if (!w.s[Vcc]) w.pc = o.target; };
    if (n == "s_movk_i32") return [](Wave& w, const Op& o) { Scalar(w, o.args[0], U(I(int16_t(Read(w, o.args[1], 0))))); };
    if (n == "s_mov_b32") return [](Wave& w, const Op& o) { Scalar(w, o.args[0], Read(w, o.args[1], 0)); };
    if (n == "s_mov_b64") return [](Wave& w, const Op& o)
        {
            const U a = Read(w, o.args[1], 0), b = Read(w, o.args[1], 0, 1);
            Scalar(w, o.args[0], a);
            Scalar(w, o.args[0], b, 1);
        };
    if (n == "s_not_b32") return [](Wave& w, const Op& o) { const U x = ~Read(w, o.args[1], 0); Scalar(w, o.args[0], x); w.scc = x != 0; };
    if (n == "s_mulk_i32") return [](Wave& w, const Op& o) { Scalar(w, o.args[0], Read(w, o.args[0], 0) * U(I(int16_t(Read(w, o.args[1], 0))))); };
    if (n == "s_bitcmp0_b32") return [](Wave& w, const Op& o) { w.scc = !(Read(w, o.args[0], 0) >> (Read(w, o.args[1], 0) & 31) & 1); };
    if (n == "s_bitcmp1_b32") return [](Wave& w, const Op& o) { w.scc = Read(w, o.args[0], 0) >> (Read(w, o.args[1], 0) & 31) & 1; };
    if (n.starts_with("s_cmp_"))
    {
        string c = n.substr(6);
        if (c.starts_with("lg_")) c = "ne_u32";
        return [f = Compares.at(c)](Wave& w, const Op& o) { w.scc = f(Read(w, o.args[0], 0), Read(w, o.args[1], 0)); };
    }
    if (const auto it = Scalars.find(n); it != Scalars.end())
        return [f = it->second](Wave& w, const Op& o)
            {
                const auto [x, c] = f(Read(w, o.args[1], 0), Read(w, o.args[2], 0), w.scc);
                Scalar(w, o.args[0], x);
                w.scc = c;
            };
    if (n.starts_with("s_load_dword") || n.starts_with("s_buffer_load_dword"))
        return [count = Dwords(n), buffer = n.starts_with("s_buffer")](Wave& w, const Op& o)
            {
                U offset = Read(w, o.args[2], 0) + Mod(o, "offset");
                vector<U> x(count);
                if (offset & 3) Fail("misaligned " + o.text);
                if (buffer)
                {
                    const auto d = Described(w, o, o.args[1]);
                    for (U i = 0; i < count; i++)
                        if (uint64_t(offset) + 4 * i + 4 <= d.bytes)
                        {
                            const U* p = w.memory->At(d.va + offset + 4 * i, 1);
                            if (!p) Fail("address of " + o.text);
                            x[i] = *p;
                        }
                        else
                            w.memory->outside++;
                }
                else
                {
                    const uint64_t va = uint64_t(Read(w, o.args[1], 0, 1)) << 32 | Read(w, o.args[1], 0);
                    const U* p = w.memory->At(va + offset, count);
                    if (!p) Fail("address of " + o.text);
                    copy_n(p, count, x.begin());
                }
                for (U i = 0; i < count; i++)
                    Scalar(w, o.args[0], x[i], i);
            };
    if (n.starts_with("buffer_load_dword") || n.starts_with("buffer_store_dword"))
        return [count = Dwords(n), store = n.starts_with("buffer_store")](Wave& w, const Op& o)
            {
                if (!o.mods.contains("offen")) Fail("addressing of " + o.text);
                const auto d = Described(w, o, o.args[2]);
                const U base = Read(w, o.args[3], 0), more = Mod(o, "offset");
                for (U l = 0; l < Lanes; l++)
                {
                    if (!(w.s[Exec] >> l & 1)) continue;
                    const uint64_t offset = U(Read(w, o.args[1], l) + more); // wraps: ACO's optimizer relies on it for raw buffers (vaddr_prevent_overflow)
                    if ((offset + base) & 3) Fail("misaligned " + o.text);
                    for (U i = 0; i < count; i++)
                    {
                        const bool in = offset + 4 * i + 4 <= uint64_t(d.bytes) - base;
                        U* p = in ? w.memory->At(d.va + base + offset + 4 * i, 1) : nullptr;
                        if (in && !p) Fail("address of " + o.text);
                        if (store && !in) Fail("store outside the buffer");
                        w.memory->outside += !in;
                        auto& r = w.v.at(o.args[0].value + i)[l];
                        if (store) *p = r;
                        else r = in ? *p : 0;
                    }
                }
            };
    if (n.starts_with("ds_") && !n.starts_with("ds_write2"))
    {
        const bool store = n.starts_with("ds_write"), two = n.starts_with("ds_read2");
        const U count = ends("b128") ? 4 : ends("b64") ? 2 : 1, stride = n.starts_with("ds_read2st64") ? 256 : 4;
        return [=](Wave& w, const Op& o)
            {
                for (U l = 0; l < Lanes; l++)
                {
                    if (!(w.s[Exec] >> l & 1)) continue;
                    const U base = Read(w, o.args[store ? 0 : 1], l);
                    for (U i = 0; i < (two ? 2 : count); i++)
                    {
                        const U at = two ? base + Mod(o, i ? "offset1" : "offset0") * stride : base + Mod(o, "offset") + 4 * i;
                        if ((two ? at & 3 : (base + Mod(o, "offset")) & (count * 4 - 1)) || at / 4 >= w.lds->size())
                            Fail("shared memory address of " + o.text);
                        auto& m = (*w.lds)[at / 4];
                        if (store) m = Read(w, o.args[1], l, i);
                        else w.v.at(o.args[0].value + i)[l] = m;
                    }
                }
            };
    }
    // ACO tests bits with it: 0x7c01 is a signaling NaN, the class of bit 0
    if (n == "v_cmp_class_f16") return [](Wave& w, const Op& o)
        {
            U mask = 0;
            for (U l = 0; l < Lanes; l++)
                if (w.s[Exec] >> l & 1)
                {
                    if (Read(w, o.args[1], l) != 0x7C01) Fail("value of " + o.text);
                    mask |= (Read(w, o.args[2], l) & 1) << l;
                }
            Scalar(w, o.args[0], mask);
        };
    if (n.starts_with("v_cmpx_") || n.starts_with("v_cmp_"))
    {
        const bool x = n.starts_with("v_cmpx_");
        return [x, f = Compares.at(n.substr(x ? 7 : 6))](Wave& w, const Op& o)
            {
                U mask = 0;
                for (U l = 0; l < Lanes; l++)
                    if (w.s[Exec] >> l & 1)
                        mask |= U(f(Read(w, o.args[x ? 0 : 1], l), Read(w, o.args[x ? 1 : 2], l))) << l;
                if (x) w.s[Exec] = mask;
                else Scalar(w, o.args[0], mask);
            };
    }
    if (n == "v_cndmask_b32") return [](Wave& w, const Op& o)
        {
            const U mask = Read(w, o.args[3], 0);
            for (U l = 0; l < Lanes; l++)
                if (w.s[Exec] >> l & 1)
                    w.v.at(o.args[0].value)[l] = Read(w, o.args[mask >> l & 1 ? 2 : 1], l);
        };
    if (n == "s_addk_i32") return [](Wave& w, const Op& o) { U a = Read(w, o.args[0], 0), b = U(I(int16_t(Read(w, o.args[1], 0)))); w.scc = (~(a ^ b) & (a ^ (a + b))) >> 31; Scalar(w, o.args[0], a + b); };
    if (n == "s_bitset0_b32") return [](Wave& w, const Op& o) { Scalar(w, o.args[0], Read(w, o.args[0], 0) & ~(1u << (Read(w, o.args[1], 0) & 31))); };
    if (n == "v_mad_u16") {
        array<bool,4> hi{}; if (op.mods.contains("op_sel")) for (U i = 0; i < 4; i++) hi[i] = op.mods["op_sel"].at(1 + 2 * i) == '1';
        return [hi](Wave& w, const Op& o) { for (U l = 0; l < Lanes; l++) if (w.s[Exec] >> l & 1) {
            U x[3]; for (U i = 0; i < 3; i++) { x[i] = Read(w, o.args[1 + i], l); x[i] = hi[i] ? x[i] >> 16 : x[i] & 0xFFFF; }
            U q = (x[0] * x[1] + x[2]) & 0xFFFF; auto& d = w.v.at(o.args[0].value)[l];
            d = hi[3] ? (d & 0xFFFF) | q << 16 : (d & 0xFFFF0000) | q; } }; }
    if (n == "v_mad_u32_u16") return [](Wave& w, const Op& o) { if (o.mods.size()) Fail(o.text); for (U l = 0; l < Lanes; l++) if (w.s[Exec] >> l & 1)
            w.v.at(o.args[0].value)[l] = (Read(w, o.args[1], l) & 0xFFFF) * (Read(w, o.args[2], l) & 0xFFFF) + Read(w, o.args[3], l); };
    if (n == "v_subrev_co_u32" || n == "v_subrev_co_ci_u32" || n == "v_add_co_ci_u32") return [sub = n[2] == 's', ci = n.find("_ci_") != string::npos](Wave& w, const Op& o) {
            U in = ci ? Read(w, o.args[4], 0) : 0, out = 0; for (U l = 0; l < Lanes; l++) if (w.s[Exec] >> l & 1) {
                uint64_t a = Read(w, o.args[2], l), b = Read(w, o.args[3], l), c = in >> l & 1; uint64_t q = sub ? b - a - c : a + b + c;
                out |= U(sub ? b < a + c : q >> 32 != 0) << l; w.v.at(o.args[0].value)[l] = U(q); } Scalar(w, o.args[1], out); };
    if (n.starts_with("ds_write2")) return [st = n.starts_with("ds_write2st64") ? 256u : 4u](Wave& w, const Op& o) { for (U l = 0; l < Lanes; l++) if (w.s[Exec] >> l & 1) for (U i = 0; i < 2; i++) {
            U at = Read(w, o.args[0], l) + Mod(o, i ? "offset1" : "offset0") * st; if (at & 3 || at / 4 >= w.lds->size()) Fail("lds " + o.text); (*w.lds)[at / 4] = Read(w, o.args[1 + i], l); } };
    if (n == "v_readfirstlane_b32") return [](Wave& w, const Op& o)
        { Scalar(w, o.args[0], Read(w, o.args[1], w.s[Exec] ? U(countr_zero(w.s[Exec])) : 0)); };
    if (n == "v_lshrrev_b64") return [](Wave& w, const Op& o)
        {
            for (U l = 0; l < Lanes; l++)
                if (w.s[Exec] >> l & 1)
                {
                    const uint64_t x = (uint64_t(Read(w, o.args[2], l, 1)) << 32 | Read(w, o.args[2], l)) >> (Read(w, o.args[1], l) & 63);
                    w.v.at(o.args[0].value)[l] = U(x);
                    w.v.at(o.args[0].value + 1)[l] = U(x >> 32);
                }
        };
    if (n == "v_dot4c_i32_i8") return [](Wave& w, const Op& o)
        {
            auto& d = w.v.at(o.args[0].value);
            for (U l = 0; l < Lanes; l++)
                if (w.s[Exec] >> l & 1)
                    d[l] += Dot(Read(w, o.args[1], l), Read(w, o.args[2], l));
        };
    if (const auto it = Packed.find(n); it != Packed.end())
    {
        array<bool, 3> high{ true, true, true };
        if (const auto m = op.mods.find("op_sel_hi"); m != op.mods.end())
            for (U i = 0; i < it->second.first; i++)
                high[i] = m->second.at(1 + 2 * i) == '1';
        return [high, args = it->second.first, f = it->second.second](Wave& w, const Op& o)
            {
                for (U l = 0; l < Lanes; l++)
                    if (w.s[Exec] >> l & 1)
                    {
                        U lo[3]{}, hi[3]{};
                        for (U i = 0; i < args; i++)
                        {
                            const U x = Read(w, o.args[1 + i], l);
                            lo[i] = x & 0xFFFF, hi[i] = high[i] ? x >> 16 : x & 0xFFFF;
                        }
                        w.v.at(o.args[0].value)[l] = (f(lo[0], lo[1], lo[2]) & 0xFFFF) | f(hi[0], hi[1], hi[2]) << 16;
                    }
            };
    }
    if (const auto it = Vector.find(n); it != Vector.end())
    {
        const auto sel = [&](const char* m) { const auto i = op.mods.find(m); return i == op.mods.end() ? string("DWORD") : i->second; };
        const string dst = sel("dst_sel"), src[3]{ sel("src0_sel"), sel("src1_sel"), "DWORD" };
        if (sdwa && op.mods.contains("dst_unused") && op.mods["dst_unused"] != "UNUSED_PAD") Fail(op.text);
        if (op.args.size() != it->second.first + 1) Fail("operands of " + op.text);
        return [=, args = it->second.first, f = it->second.second](Wave& w, const Op& o)
            {
                auto& d = w.v.at(o.args[0].value);
                for (U l = 0; l < Lanes; l++)
                    if (w.s[Exec] >> l & 1)
                    {
                        U x[3]{};
                        for (U i = 0; i < args; i++)
                        {
                            x[i] = Read(w, o.args[1 + i], l);
                            if (sdwa) x[i] = Select(x[i], src[i], o.args[1 + i].sext);
                        }
                        U r = f(x[0], x[1], x[2]);
                        if (dst != "DWORD") r = dst[0] == 'B' ? (r & 0xFF) << (8 * (dst.back() - '0')) : (r & 0xFFFF) << (16 * (dst.back() - '0'));
                        d[l] = r;
                    }
            };
    }
    Fail("no emulation of " + op.text);
}

Operand Parse(string t, const string& text)
{
    Operand o;
    if (t.starts_with("sext(")) { o = Parse(t.substr(5, t.size() - 6), text); o.sext = true; return o; }
    if (t.size() > 1 && t[0] == '-' && !isdigit(t[1])) { o = Parse(t.substr(1), text); o.neg = true; return o; }
    if (t[0] == '|') { o = Parse(t.substr(1, t.size() - 2), text); o.abs = true; return o; }
    if (const map<string, U> named{ { "vcc_lo", Vcc }, { "vcc_hi", Vcc + 1 }, { "m0", M0 }, { "null", Null }, { "exec_lo", Exec }, { "exec_hi", Exec + 1 }, { "vcc", Vcc } };
        named.contains(t))
        return { Operand::Scalar, named.at(t) };
    if ((t[0] == 's' || t[0] == 'v') && t.size() > 1)
    {
        o.kind = t[0] == 's' ? Operand::Scalar : Operand::Vector;
        if (t[1] == '[')
        {
            o.value = U(stoul(t.substr(2)));
            o.count = U(stoul(t.substr(t.find(':') + 1))) - o.value + 1;
        }
        else
            o.value = U(stoul(t.substr(1)));
        return o;
    }
    if (t.starts_with("0x")) return { Operand::Constant, U(stoul(t, nullptr, 16)) };
    if (t.find('.') != string::npos) return { Operand::Constant, bit_cast<U>(stof(t)) };
    if (isdigit(t[0]) || t[0] == '-') return { Operand::Constant, U(stol(t)) };
    Fail("operand " + t + " of " + text);
}

struct Line { U address; string text; };
vector<Line> Disassemble(const string& file)
{
    vector<Line> lines;
    FILE* p = popen(("llvm-objdump -d --mcpu=" + Cpu + " " + file).c_str(), "r");
    if (!p) Fail("llvm-objdump");
    char buffer[1024];
    while (fgets(buffer, sizeof(buffer), p))
    {
        string l = buffer;
        const auto at = l.rfind("// ");
        if (l[0] != '\t' || at == string::npos) continue;
        string text = l.substr(1, at - 1);
        while (!text.empty() && isspace(text.back())) text.pop_back();
        lines.push_back({ U(stoul(l.substr(at + 2), nullptr, 16)), text });
    }
    if (pclose(p) || lines.empty()) Fail("llvm-objdump of " + file);
    return lines;
}

vector<Op> Decode(const Aco22::Binary& object)
{
    const string file = "/tmp/check_unet_" + to_string(getpid()) + ".elf";
    vector<unsigned char> bytes(object.bytes, object.bytes + object.size);
    // The .text section starts at the object's 256th byte, its first two instructions have the table's address
    const U text = Aco22::Lo - 4;
    vector<Line> lines;
    // LLVM doesn't disassemble a load into s[92:107], the last scalar registers and vcc, which the hardware has and
    // ACO uses. Such a load is shown to it with s[0:15] and gets its registers back below
    map<U, U> loads;
    for (;;)
    {
        FILE* f = fopen(file.c_str(), "wb");
        if (!f || fwrite(bytes.data(), 1, bytes.size(), f) != bytes.size() || fclose(f)) Fail("writing " + file);
        lines = Disassemble(file);
        bool again = false;
        for (const auto& l : lines)
        {
            if (!l.text.starts_with(".long")) continue;
            U word;
            memcpy(&word, &bytes[text + l.address], 4);
            // a third operand that the instruction hasn't, given as the constant 0: LLVM wants its field empty
            if ((word >> 16 == 0xD56A) || (word >> 16 == 0xD719) || (word >> 16 == 0xD569) || (word >> 16 == 0xD700)) {
                U w2; memcpy(&w2, &bytes[text + l.address + 4], 4);
                if ((w2 >> 18 & 511) != 128) Fail("third operand");
                w2 &= ~(511u << 18); memcpy(&bytes[text + l.address + 4], &w2, 4); again = true; break; }
            if ((word & 0xFFFFFFC0u & ~(127u << 6)) != 0xF4300000u || (word >> 6 & 127) + 15 > Vcc + 1) Fail("unknown instruction " + l.text);
            loads[l.address] = word >> 6 & 127;
            word &= ~(127u << 6);
            memcpy(&bytes[text + l.address], &word, 4);
            again = true;
            break;
        }
        if (!again) break;
    }
    remove(file.c_str());

    vector<Op> ops;
    for (const auto& l : lines)
    {
        Op op;
        op.text = l.text;
        op.address = l.address;
        const auto space = l.text.find(' ');
        op.name = l.text.substr(0, space);
        string rest = space == string::npos ? "" : l.text.substr(space + 1);
        // Operands are apart by ", ", the modifiers follow the last one
        if (op.name != "s_waitcnt" && op.name != "s_waitcnt_depctr" && op.name != "s_clause" && op.name != "s_nop")
            while (!rest.empty())
            {
                const auto comma = rest.find(", ");
                string part = rest.substr(0, comma);
                rest = comma == string::npos ? "" : rest.substr(comma + 2);
                const auto end = part.find(' ');
                string mods = end == string::npos ? "" : part.substr(end + 1);
                op.args.push_back(Parse(part.substr(0, end), l.text));
                while (!mods.empty())
                {
                    const auto next = mods.find(' ');
                    const string m = mods.substr(0, next);
                    mods = next == string::npos ? "" : mods.substr(next + 1);
                    const auto colon = m.find(':');
                    const string key = m.substr(0, colon);
                    static const vector<string> known{ "offset", "offset0", "offset1", "offen", "op_sel", "op_sel_hi", "dst_sel", "dst_unused", "src0_sel", "src1_sel" };
                    if (ranges::find(known, key) == known.end()) Fail("modifier " + m + " of " + l.text);
                    op.mods[key] = colon == string::npos ? "1" : m.substr(colon + 1);
                }
            }
        if (loads.contains(l.address)) op.args.at(0).value = loads[l.address];
        ops.push_back(op);
    }
    for (auto& op : ops)
    {
        if (op.name == "s_branch" || op.name.starts_with("s_cbranch"))
        {
            const U to = op.address + 4 + U(I(int16_t(op.args.at(0).value)) * 4);
            for (size_t i = 0; i < ops.size(); i++)
                if (ops[i].address == to) op.target = int(i);
            if (op.target < 0) Fail("target of " + op.text);
        }
        op.run = Compile(op);
    }
    return ops;
}

struct Program { vector<Op> ops; U threads, vgprs, lds; };

void Group(const Program& p, Memory& memory, U gx, U gy, mt19937& random)
{
    // What isn't an argument has any value
    vector<U> lds(p.lds / 4);
    for (auto& x : lds) x = random();
    vector<Wave> waves(p.threads / Lanes);
    for (U i = 0; i < waves.size(); i++)
    {
        auto& w = waves[i];
        for (auto& s : w.s) s = random();
        w.v.resize(p.vgprs);
        for (auto& v : w.v) for (auto& x : v) x = random();
        w.s[16] = gx, w.s[17] = gy, w.s[18] = 0;
        w.s[19] = U(waves.size()) | i << 6 | U(i == 0) << 31;
        w.s[Exec] = ~0u;
        for (U l = 0; l < Lanes; l++) w.v[0][l] = i * Lanes + l;
        w.memory = &memory;
        w.lds = &lds;
        if (Start) Start(w, i, gx, gy);
    }
    for (U left = U(waves.size()); left;)
    {
        U waiting = 0;
        for (auto& w : waves)
        {
            while (!w.done && !w.waiting)
            {
                const auto& op = p.ops.at(w.pc++);
                op.run(w, op);
                w.s[Null] = 0;
            }
            waiting += w.waiting;
        }
        left = 0;
        for (auto& w : waves) left += !w.done;
        if (waiting != left) Fail("waves that wait for ones that ended");
        for (auto& w : waves) w.waiting = false;
    }
}

struct Shape { U in, out; char kind; int lo; };
constexpr Shape Layers[]{ { 16, 16, 'p', 0 }, { 16, 32, 'p', 0 }, { 32, 64, 'p', 0 }, { 64, 128, 'p', 0 }, { 128, 64, 'c', 0 },
    { 64, 64, 'c', 0 }, { 64, 32, 'c', -128 }, { 32, 32, 'u', 0 }, { 32, 16, 'c', -128 }, { 16, 16, 'u', 0 }, { 16, 16, 'c', -128 }, { 16, 16, 'u', 0 } };

struct Tensor { U width, height, padded, rows, bytes; };
// EnsureTensor's
Tensor Sized(U w, U h, U c) { const U p = (w + 15) / 16 * 16 + 18, r = h + 4; return { w, h, p, r, c / 16 * r * p * 16 + 65536 }; }

// NetworkPort.cpp's
U Groups(const PortUNetDotVariant& v, U outW, U outH)
{
    const auto up = [](U a, U b) { return (a + b - 1) / b; };
    const U threads = v.LANES * v.WAVES / (v.OSPLIT * v.BSPLIT);
    if (v.TW)
    {
        const U tileW = v.patch ? v.TW * v.PX : v.TW, tileH = v.patch ? threads / v.TW : threads * v.PX / v.TW;
        return up(outW, tileW) * up(outH, tileH);
    }
    return v.patch ? up(up(outW, v.PX) * outH, threads) : up(outW * outH, threads * v.PX);
}

// PortUNetConvDot.comp's math for output channel oc of pixel (x, y)
struct Reference
{
    const Shape& s;
    const Tensor &in, &out, &skip;
    const vector<U> &input, &weights, &params, &skips;
    U W, H;
    vector<U> up; // the up layer's input: [block][y + 1][x + 1] of 4 words

    static I Byte(const vector<U>& b, U dword, U k) { return dword < b.size() ? int8_t(b[dword] >> (8 * k)) : 0; }
    void Upsample()
    {
        up.assign(s.in / 16 * (H + 2) * (W + 2) * 4, 0);
        for (U cb = 0; cb < s.in / 16; cb++)
            for (U y = 0; y < H; y++)
                for (U x = 0; x < W; x++)
                    for (U c = 0; c < 16; c++)
                    {
                        const auto low = [&](U py, U px) { return Byte(input, ((cb * in.rows + py) * in.padded + px) * 4 + c / 4, c % 4); };
                        const U ny = y / 2 + 1, nx = x / 2 + 1, fy = y & 1 ? ny + 1 : ny - 1, fx = x & 1 ? nx + 1 : nx - 1;
                        const I sum = low(ny, nx) * 9 + low(fy, fx) + (low(fy, nx) + low(ny, fx)) * 3;
                        const I a = Byte(skips, ((cb * skip.rows + y + 1) * skip.padded + x + 1) * 4 + c / 4, c % 4);
                        up[((cb * (H + 2) + y + 1) * (W + 2) + x + 1) * 4 + c / 4] |= U(clamp(a + sum / 16, 0, 127)) << (8 * (c % 4));
                    }
    }
    I Sum(U cx, U cy, U oc) const
    {
        const U blocks = s.in / 16;
        I sum = 0;
        for (U tap = 0; tap < 9; tap++)
            for (U cb = 0; cb < blocks; cb++)
            {
                const U pixel = s.kind == 'u' ? (cb * (H + 2) + cy + tap / 3) * (W + 2) + cx + tap % 3 :
                    (cb * in.rows + cy + tap / 3) * in.padded + cx + tap % 3;
                const auto& a = s.kind == 'u' ? up : input;
                const U tile = oc / 16 * 9 * blocks * 64 + (tap * blocks + cb) * 64 + oc % 16 * 4;
                for (U d = 0; d < 4; d++)
                    sum += I(Dot(pixel * 4 + d < a.size() ? a[pixel * 4 + d] : 0, tile + d < weights.size() ? weights[tile + d] : 0));
            }
        return sum;
    }
    U Output(U x, U y, U oc) const
    {
        I sum;
        if (s.kind == 'p')
            sum = max(max(Sum(2 * x, 2 * y, oc), Sum(2 * x + 1, 2 * y, oc)), max(Sum(2 * x, 2 * y + 1, oc), Sum(2 * x + 1, 2 * y + 1, oc)));
        else
            sum = Sum(x, y, oc);
        const float f = fma(float(sum), F(params[oc]), F(params[s.out + oc]));
        return U(clamp(I(f), s.lo, 127)) & 0xFF;
    }
};

#ifndef CHECK_MATRIX
int main(int argc, char** argv)
{
    using namespace Aco22;
    constexpr const unsigned char* legacy[]{ gfx1030, upload, gfx1032, gfx1033, gfx1034, gfx1035, gfx1036 };
    const int only = argc > 1 ? atoi(argv[1]) : -1;
    const U chip = argc > 2 ? U(atoi(argv[2])) : 1;
    map<const uint8_t*, bool> seen;
    U tests = 0;
    uint64_t compared = 0, varied = 0;
    for (const auto& o : UNetObjects)
        for (const auto* l : legacy)
        {
            Binary b;
            if (!b.Load(o.image, l[48]) || b.bytes[48] != l[48]) Fail("loading an object");
        }
    for (U layer = 0; layer < UNetLayerCount; layer++)
    {
        if (UNetVariant(layer, 0, false) == nullptr != (layer == 0 || layer == 11)) Fail("layers");
        for (U sizeClass = 0; sizeClass < 3; sizeClass++)
        {
            const auto* v = UNetVariant(layer, sizeClass, true);
            if (!v || (Layers[layer].kind == 'u') != v->fused) Fail("variant");
            if (!UNetGrid(*v, 1).image) Fail("no object of layer " + to_string(layer));
            if ((only >= 0 && U(only) != layer) || seen[v->blob]) continue;
            seen[v->blob] = true;
            const auto& s = Layers[layer];
            // An odd size, one of whole tiles, and one smaller than a tile
            for (const auto& [outW, outH] : { pair<U, U>{ 37, 11 }, { 64, 16 }, { 5, 3 } })
            {
                mt19937 random(layer * 100 + sizeClass * 10 + outW);
                const U convW = s.kind == 'p' ? 2 * outW : outW, convH = s.kind == 'p' ? 2 * outH : outH;
                const Tensor out = Sized(outW, outH, s.out), skip = Sized(outW, outH, s.in);
                const Tensor in = s.kind == 'p' ? Sized(convW - (outW & 1), convH - (outH & 1), s.in) :
                    s.kind == 'u' ? Sized((outW + 1) / 2, (outH + 1) / 2, s.in) : Sized(outW, outH, s.in);
                Memory memory;
                const auto add = [&](uint64_t va, U bytes) -> vector<U>&
                    {
                        memory.buffers.push_back({ va, vector<U>(bytes / 4) });
                        for (auto& x : memory.buffers.back().data) x = random();
                        return memory.buffers.back().data;
                    };
                memory.buffers.reserve(6);
                // Addresses over 4 GB apart, with high halves that aren't sign extensions
                constexpr uint64_t VaIn = 0x8001'2340'0000, VaWt = 0x12'fff0'0000, VaP = 0x7fff'0001'0000, VaOut = 0x9'8765'0000, VaSkip = 0x4'0000'0000, VaTable = 0x2345'9234'0000;
                auto& input = add(VaIn, in.bytes);
                auto& weights = add(VaWt, s.out * s.in * 9);
                auto& params = add(VaP, (s.out * 8 + 4095) / 4096 * 4096);
                auto& output = add(VaOut, out.bytes);
                auto& skips = add(VaSkip, skip.bytes);
                auto& words = add(VaTable, 4096);
                // Outputs over the whole range, with some clamped at both ends
                uniform_real_distribution<float> scale(0.5f, 1.5f), bias(-20.0f, 60.0f);
                for (U i = 0; i < s.out; i++)
                {
                    params[i] = bit_cast<U>(scale(random) * 60.0f / (5461.0f * sqrt(float(s.in * 9))));
                    params[s.out + i] = bit_cast<U>(bias(random));
                }

                const U kc[12]{ convW, convH, out.padded, 0, in.rows, in.padded, outW, outH, out.rows, 0, s.kind == 'u' ? skip.padded : 0, s.kind == 'u' ? skip.rows : 0 };
                const auto grid = UNetGrid(*v, Groups(*v, outW, outH));
                if (grid.y != s.out / (v->OC * v->OSPLIT)) Fail("grid");
                Table table;
                UNetWords(table, kc, grid.spatial);
                if (!table.Add(1, VaIn, in.bytes) || !table.Add(2, VaWt, weights.size() * 4) || !table.Add(3, VaP, params.size() * 4) ||
                    !table.Add(4, VaP + s.out * 4, params.size() * 4 - s.out * 4) || !table.Add(5, VaOut, out.bytes) ||
                    (s.kind == 'u' && !table.Add(6, VaSkip, skip.bytes)))
                    Fail("table");
                fill(words.begin(), words.end(), 0);
                copy_n(table.words, 48, words.begin());

                Binary object;
                if (!object.Load(*grid.image, legacy[chip][48])) Fail("object");
                object.Bind(VaTable);
                // The registers and the shared memory the object asks for
                const auto field = [&](const string& name)
                    {
                        const string bytes(reinterpret_cast<const char*>(object.bytes), object.size);
                        const auto at = bytes.find(name) + name.size();
                        const auto* p = object.bytes + at;
                        return *p < 128 ? U(*p) : *p == 0xCC ? U(p[1]) : *p == 0xCD ? U(p[1]) << 8 | p[2] : (Fail("metadata"), 0u);
                    };
                const Program program{ Decode(object), grid.threads, field(".vgpr_count"), field(".lds_size") };
                if (field(".wavefront_size") != 32 || field(".user_sgprs") != 16) Fail("metadata");

                const auto before = output;
                // Outside the grid and with other words: nothing is written
                Group(program, memory, grid.x, 0, random);
                Group(program, memory, 0, grid.y, random);
                for (U i = 13; i < 16; i++)
                {
                    words[i] ^= 1;
                    Group(program, memory, 0, 0, random);
                    words[i] ^= 1;
                }
                if (output != before) Fail("a guard of layer " + to_string(layer));

                for (U y = 0; y < grid.y; y++)
                    for (U x = 0; x < grid.x; x++)
                        Group(program, memory, x, y, random);

                Reference r{ s, in, out, skip, input, weights, params, skips, convW, convH, {} };
                if (s.kind == 'u') r.Upsample();
                auto expected = before;
                U least = 255, most = 0;
                for (U oc = 0; oc < s.out; oc++)
                    for (U y = 0; y < outH; y++)
                        for (U x = 0; x < outW; x++)
                        {
                            const U b = r.Output(x, y, oc);
                            auto& e = expected[((oc / 16 * out.rows + y + 1) * out.padded + x + 1) * 4 + oc % 16 / 4];
                            e = (e & ~(0xFFu << (8 * (oc % 4)))) | b << (8 * (oc % 4));
                            least = min(least, b), most = max(most, b), compared++;
                            varied += b != 0 && b != 127 && b != 0x80;
                        }
                U different = 0;
                for (size_t i = 0; i < output.size(); i++) different += output[i] != expected[i];
                if (different) Fail("layer " + to_string(layer) + " class " + to_string(sizeClass) + " " + to_string(outW) + "x" + to_string(outH) + ": " + to_string(different) + " words differ");
                printf("layer %2u class %u %ux%u: the same bytes, %u x %u groups of %u, %zu instructions, %u reads past an end\n", layer, sizeClass,
                    outW, outH, grid.x, grid.y, grid.threads, program.ops.size(), memory.outside);
                fflush(stdout);
                tests++;
            }
        }
    }
    printf("PASS %u runs, %llu output bytes, %.0f%% of them not clamped.\n", tests, (unsigned long long)compared, 100.0 * varied / compared);
}
#endif
