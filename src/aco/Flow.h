// RDNA 2 native flow. Keep the chosen kernel and both dispatch axes together.
#pragma once
#include "DirectTargets.h"
#include "FlowObjects.h"
#include <cstdint>
#include <cstring>
#include <initializer_list>

namespace Aco22
{
    enum class Flow : unsigned { Legacy, Refine, Small, Medium, Large, Matrix }; // Matrix: RDNA 3's and 4's (Matrix.h)
    struct Grid
    {
        Flow kind = Flow::Legacy;
        unsigned threads = 0, spatial = 0, x = 0, y = 0;
        const FlowImage* image = nullptr; // the U-Net's kernels (UNet.h) and the matrix ones (Matrix.h), kind doesn't say which then
    };

    constexpr Grid DispatchGrid(Flow kind, unsigned width, unsigned height)
    {
        const bool medium = kind == Flow::Medium;
        const bool refine = kind == Flow::Legacy || kind == Flow::Refine;
        const unsigned pixels = (medium || kind == Flow::Small) ? 32 : 64;
        const unsigned channels = refine ? 4 : medium ? 28 : 14;
        const unsigned threads = kind == Flow::Legacy ? 256 : refine ? 64 : kind == Flow::Large ? 192 : 96;
        const auto count = (uint64_t(width) * height + pixels - 1) / pixels;
        if (!count || count > 65535 || unsigned(kind) > unsigned(Flow::Large))
            return {};
        const unsigned spatial = unsigned(count);
        return { kind, threads, spatial, medium ? channels : spatial, medium ? spatial : channels };
    }

    // The PAL network root spills 48 DWORDs. The first 16 are constants,
    // followed by the eight storage descriptors of the port's SPIR-V layout.
    struct Table
    {
        uint32_t words[48]{};
        // A descriptor's last word. GFX10.3 raw buffer: XYZW, 32_FLOAT, RESOURCE_LEVEL, OOB_SELECT_RAW
        uint32_t format = 0x31016FACu;
        bool Add(unsigned slot, uint64_t va, uint64_t bytes)
        {
            if (!va || (va >> 48) || (va & 3) || !bytes || bytes > UINT32_MAX || slot >= 8)
                return false;
            const auto p = words + 16 + slot * 4;
            p[0] = uint32_t(va);
            p[1] = uint32_t(va >> 32);
            p[2] = uint32_t(bytes);
            p[3] = format;
            return true;
        }
    };

    struct Binary
    {
        alignas(256) unsigned char bytes[24 * 1024];
        unsigned size = 0, hash = 0, api = 0;

        // Reconstruct one of the seven verified objects before binding its table.
        bool Load(Flow kind, const unsigned char* legacy)
        {
            if (!legacy || unsigned(kind) > unsigned(Flow::Large))
                return false;
            if (kind == Flow::Legacy)
            {
                static_assert(sizeof(upload) <= sizeof(bytes));
                size = sizeof(upload);
                hash = Hash;
                api = Api;
                std::memcpy(bytes, legacy, size);
                return true;
            }
            return Load(FlowImages[unsigned(kind) - 1], legacy[48]);
        }

        bool Load(const FlowImage& image, unsigned char machine)
        {
            if (image.bytes > sizeof(bytes) || image.bytes < Hi + 4 ||
                image.api + 17 > image.bytes || image.hash + 17 > image.bytes)
                return false;
            for (const auto& target : image.targets)
            {
                if (target.machine != machine)
                    continue;
                size = image.bytes;
                hash = image.hash;
                api = image.api;
                std::memcpy(bytes, image.data, size);
                bytes[48] = target.machine;
                std::memcpy(bytes + image.api, target.api, sizeof(target.api));
                std::memcpy(bytes + hash, target.internal, sizeof(target.internal));
                return true;
            }
            return false;
        }

        // The table's address is in the code, so each table makes another object of the same kernel. They need hashes of their own, all four
        // words: the internal hash's second one is what a driver looks for in its pipeline cache (LLVM's AMDGPUUsage, AMDPAL metadata).
        // Up to v23's first test only the first one changed. An RX 6600 then ran a flow net's first ACO layer right and the next one
        // wrote nothing, as if it had got the first one's code, with its table. The words don't change alike, as a driver may fold them into one
        void Bind(uint64_t addr)
        {
            const uint32_t lo = uint32_t(addr), hi = uint32_t(addr >> 32);
            std::memcpy(bytes + Lo, &lo, 4);
            std::memcpy(bytes + Hi, &hi, 4);
            uint64_t state = addr;
            for (const unsigned at : { hash, hash + 9, api, api + 9 }) // a byte between them says that another integer follows
            {
                state += 0x9E3779B97F4A7C15ull; // SplitMix64
                uint64_t x = state;
                x = (x ^ x >> 30) * 0xBF58476D1CE4E5B9ull;
                x = (x ^ x >> 27) * 0x94D049BB133111EBull;
                x ^= x >> 31;
                for (unsigned j = 0; j < 8; j++)
                    bytes[at + j] ^= static_cast<unsigned char>(x >> (8 * j));
            }
        }
    };
}
