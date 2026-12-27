// RDNA 2 native flow. Keep the chosen kernel and both dispatch axes together.
#pragma once
#include "DirectTargets.h"
#include "FlowObjects.h"
#include <cstdint>
#include <cstring>

namespace Aco22
{
    enum class Flow : unsigned { Legacy, Refine, Small, Medium, Large };
    struct Grid
    {
        Flow kind = Flow::Legacy;
        unsigned threads = 0, spatial = 0, x = 0, y = 0;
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

    struct Binary
    {
        alignas(256) unsigned char bytes[sizeof(FlowAcoRefine)];
        unsigned size = 0, hash = 0;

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
                std::memcpy(bytes, legacy, size);
                return true;
            }
            const FlowImage& image = FlowImages[unsigned(kind) - 1];
            if (image.bytes > sizeof(bytes) || image.bytes < Hi + 4 ||
                image.api + 17 > image.bytes || image.hash + 17 > image.bytes)
                return false;
            for (const auto& target : image.targets)
            {
                if (target.machine != legacy[48])
                    continue;
                size = image.bytes;
                hash = image.hash;
                std::memcpy(bytes, image.data, size);
                bytes[48] = target.machine;
                std::memcpy(bytes + image.api, target.api, sizeof(target.api));
                std::memcpy(bytes + hash, target.internal, sizeof(target.internal));
                return true;
            }
            return false;
        }

        void Bind(uint64_t addr)
        {
            const uint32_t lo = uint32_t(addr), hi = uint32_t(addr >> 32);
            std::memcpy(bytes + Lo, &lo, 4);
            std::memcpy(bytes + Hi, &hi, 4);
            for (unsigned j = 0; j < 8; j++)
                bytes[hash + j] ^= static_cast<unsigned char>(addr >> (8 * j));
        }
    };
}
