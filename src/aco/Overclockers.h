// RDNA 3 and 4 on native D3D12: XeFG's networks on Overclockers' kernels, compiled by ACO (OverclockersObjects.h). The kernels, the
// arguments they take, which of them runs at which size and their dispatches are from Overclockers' XeFG-Native-ACO
// (https://github.com/Overclockers/XeFG-Native-ACO, src/NativeAco.h and src/NetworkPort.cpp, GPLv3), derived from FakeMichau's
// dlssg-to-xefg, whose tensors and weights they read. Two of their choices aren't here: the refinement net has the port's tensors at
// every size (theirs has the channels in rows above 1440p), and the image passes around the networks stay this port's
#pragma once
#include "OverclockersObjects.h"
#include <algorithm>
#include <cstring>

namespace Overclockers
{
    using Aco22::Target;
    using Aco22::Matrices;

    // One buffer of the port's: an address and the bytes from there to its end
    struct Memory { uint64_t va = 0, bytes = 0; };
    // The port's tensor
    struct Tensor
    {
        Memory memory;
        uint32_t width = 0, height = 0, channels = 0, padded = 0, rows = 0;
    };

    // A dispatch. The root signature has 48 constants, of which the last 32 are the descriptors of up to eight buffers, and four
    // tables for descriptors of XeFG's own, which the caller sets
    struct Pass
    {
        Kernel kernel = Kernel::Count;
        uint32_t words[48]{};
        uint32_t used = 16, x = 0, y = 0, z = 1;
        bool valid = true;

        void Buffer(uint32_t slot, const Target& target, const Memory& m)
        {
            valid = valid && slot < 8 && m.va && !(m.va >> 48) && !(m.va & 3) && m.bytes;
            uint32_t* const d = words + 16 + 4 * slot;
            d[0] = uint32_t(m.va);
            d[1] = uint32_t(m.va >> 32);
            d[2] = uint32_t(std::min<uint64_t>(m.bytes, UINT32_MAX & ~3u));
            d[3] = target.Format();
            used = std::max(used, 16 + 4 * (slot + 1));
        }
        bool Valid() const { return valid && kernel != Kernel::Count && x && y && z && x <= 65535 && y <= 65535 && z <= 65535; }
    };

    constexpr uint32_t Over(uint32_t n, uint32_t by) { return (n + by - 1) / by; }

    inline Pass Make(Kernel kernel, const Target& target, const uint32_t* constants, uint32_t count, std::initializer_list<Memory> buffers,
        uint32_t x, uint32_t y, uint32_t z)
    {
        Pass p;
        p.kernel = kernel;
        std::copy_n(constants, count, p.words);
        uint32_t slot = 0;
        for (const auto& b : buffers)
            p.Buffer(slot++, target, b);
        p.x = x, p.y = y, p.z = z;
        return p;
    }

    // ---- The coarse net. The output is always buffer 2 where a kernel writes a tensor. c: the port's constants of its own pass

    // Table 1: XeFG's features
    inline Pass CoarseIn(const Target& t, const uint32_t (&c)[12], const Memory& weights, const Memory& params, const Memory& out)
    {
        return Make(Kernel::CoarseIn, t, c, 12, { weights, params, out }, Over(c[0], 4), Over(c[1], 4), 2);
    }

    // Layers 1 to 7 of the coarse net (224 channels) and 1 to 7 of the refinement one (64)
    inline Pass FlowConv(const Target& t, uint32_t layer, const Tensor& src, const Tensor& dst, const Memory& weights, const Memory& params,
        uint32_t posScale, uint32_t shifts, uint32_t clamp)
    {
        const bool wide = dst.channels == 224, patch = wide && (layer == 1 || (t.matrices == Matrices::Rdna4 && dst.width <= 40));
        const Kernel kernel = !wide ? layer == 1 ? Kernel::RefineDown : Kernel::RefineColumns :
            layer == 1 ? Kernel::CoarseDown : patch ? Kernel::CoarseScatter : Kernel::CoarseRows;
        uint32_t c[11]{ dst.width, dst.height, dst.padded, dst.rows, posScale, shifts, clamp, src.width, src.height, src.padded, src.rows };
        return Make(kernel, t, c, layer == 1 ? 11 : 7, { weights, params, dst.memory, src.memory }, Over(dst.width, patch ? 4 : 16),
            Over(dst.height, 4), wide ? 4 : 1);
    }

    // Table 4: XeFG's flow
    inline Pass CoarseHead(const Target& t, const uint32_t (&c)[12], const Memory& last, const Memory& first, const Memory& weights,
        const Memory& params)
    {
        return Make(Kernel::CoarseHead, t, c, 12, { last, first, weights, params }, Over(c[2] / 2 * c[1], 8), 1, 1);
    }

    // ---- The refinement net

    // Tables 1 and 2: XeFG's flow and features
    inline Pass RefineIn(const Target& t, const uint32_t (&c)[16], const Memory& weights, const Memory& params, const Memory& out)
    {
        return Make(Kernel::RefineIn, t, c, 16, { weights, params, out }, Over(c[4], 8), Over(c[5], 4), 1);
    }

    // Layer 7 and the head in one, where the head's grid (gx, gy) is the layer's. head: its constants. Tables 1, 2 and 4: XeFG's weights
    // and biases of the head and its flow. keep: layer 7's output is written to last too
    inline bool Fuses(const Tensor& t, const uint32_t* head, uint32_t gx, uint32_t gy) { return gx == t.width && std::min(head[5] / 2, gy) == t.height; }
    inline Pass RefineFused(const Target& t, const Tensor& src, const Tensor& first, const Tensor& last, bool keep, const Memory& weights,
        const Memory& params, uint32_t posScale, uint32_t shifts, uint32_t clamp, const uint32_t* head)
    {
        const uint32_t c[13]{ src.width, src.height, src.padded, src.rows, posScale, shifts, clamp, head[2], head[7], head[8], first.padded,
            first.rows, keep };
        return Make(Kernel::RefineFused, t, c, 13, { weights, params, keep ? last.memory : src.memory, src.memory, first.memory },
            Over(src.width, 16), Over(src.height, 4), 1);
    }

    // The same tables
    inline Pass RefineHead(const Target& t, const uint32_t (&c)[16], const Memory& last, const Memory& first)
    {
        return Make(Kernel::RefineHead, t, c, 16, { last, first }, Over(c[15] & 0xFFFF, 16), Over(std::min(c[5] / 2, c[15] >> 16), 4), 1);
    }

    // ---- The U-Net

    constexpr uint32_t UNetLast = 11;
    // The kernel of a layer in a network of the input width W. Up to 1440p's 1280 theirs have a set of its own on RDNA 4
    constexpr Kernel UNetKernel(const Target& t, uint32_t layer, uint32_t W)
    {
        constexpr Kernel large[]{ Kernel::Pool0, Kernel::Pool1, Kernel::Pool2, Kernel::Pool3, Kernel::Conv4, Kernel::Up5, Kernel::Conv6,
            Kernel::Up7, Kernel::Conv8, Kernel::Up9, Kernel::Conv10, Kernel::TailInterior };
        constexpr Kernel narrow[]{ Kernel::Pool0Parity, Kernel::Pool1Direct, Kernel::Pool2Direct, Kernel::Pool3Direct };
        const bool qhd = t.matrices == Matrices::Rdna4 && W <= 1280;
        return qhd && layer == UNetLast ? Kernel::TailRows : qhd && layer < 4 ? narrow[layer] : large[layer];
    }

    // Layers 0 to 10. in: the layer before, null for the first one, whose input is XeFG's texture (table 1) of W x H. skip: of the up
    // layers, which make their input themselves
    inline Pass UNetLayer(const Target& t, uint32_t layer, uint32_t W, uint32_t H, const Tensor* in, const Tensor* skip, const Tensor& out,
        const Memory& weights, const Memory& params)
    {
        const uint32_t c[12]{ out.width, out.height, out.padded, out.rows, in ? in->width : W, in ? in->height : H, in ? in->padded : 0,
            in ? in->rows : 0, skip ? skip->padded : 0, skip ? skip->rows : 0 };
        // Output channels of a wave, waves next to each other for more of them, rows of a group
        const uint32_t channels = layer == 2 || layer == 3 ? 32 : 16, waves = std::min(4u, out.channels / channels);
        const uint32_t rows = (layer < 4 ? 4 : 16) / waves;
        Pass p = Make(UNetKernel(t, layer, W), t, c, 12, { weights, params, out.memory }, Over(out.width, 16), Over(out.height, rows),
            out.channels / (channels * waves));
        if (in)
            p.Buffer(3, t, in->memory);
        if (skip)
        {
            p.Buffer(4, t, skip->memory);
            p.Buffer(5, t, in->memory); // for their diagnostics, not written with c[10] at 0
        }
        return p;
    }

    // The last layer. Tables 1 and 4: XeFG's input and output textures of W x H
    inline Pass UNetTail(const Target& t, uint32_t W, uint32_t H, const Tensor& in, const Memory& weights, const Memory& params)
    {
        const uint32_t c[4]{ W, H, in.padded, 0 }; // 0: their diagnostics' buffer isn't written
        return Make(UNetKernel(t, UNetLast, W), t, c, 4, { in.memory, weights, params, in.memory }, Over(W, 32), Over(H, 16), 1);
    }

    // The last layer and the composition in one, which writes the generated frame of width x height itself. numbers: the 28 that this
    // port's compositions by the motion map have from their 21st constant on (TunedMap::CompositionNumbers). Its tables are ComposeTables
    constexpr uint32_t ComposeNumbers = 28;
    inline Pass UNetCompose(uint32_t W, uint32_t H, const Tensor& in, const Memory& weights, const Memory& params, uint32_t width,
        uint32_t height, const uint32_t* numbers)
    {
        Pass p;
        p.kernel = Kernel::TailCompose;
        uint32_t at = 0;
        for (const auto* m : { &in.memory, &weights, &params })
        {
            p.valid = p.valid && m->va && !(m->va >> 48) && !(m->va & 15) && m->bytes;
            p.words[at++] = uint32_t(m->va);
            p.words[at++] = uint32_t(m->va >> 32);
        }
        for (const uint32_t w : { in.padded, 0u, W, H, width, height })
            p.words[at++] = w;
        std::copy_n(numbers, ComposeNumbers, p.words + at);
        p.used = at + ComposeNumbers;
        p.valid = p.valid && W == Over(width, 2) && H == Over(height, 2) && in.width == W && in.height == H;
        p.x = Over(W, 16), p.y = Over(H, 8);
        return p;
    }

    inline const Object* Find(const Target& target, Kernel kernel)
    {
        for (const auto& o : Objects)
            if (o.kernel == kernel && o.machine == target.machine)
                return &o;
        return nullptr;
    }
    // An object's code can be the one of another chip, where both are the same
    inline bool Load(const Object& object, unsigned char* bytes, size_t size)
    {
        if (object.bytes > size)
            return false;
        std::memcpy(bytes, object.data, object.bytes);
        bytes[48] = object.machine;
        return true;
    }
    constexpr size_t MostBytes = [] { size_t most = 0; for (const auto& o : Objects) most = std::max<size_t>(most, o.bytes); return most; }();
    constexpr uint32_t Threads = 128;
}
