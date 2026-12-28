// RDNA 2 native fusion U-Net. The objects are the port's Vulkan kernels compiled by ACO, found by their SPIR-V.
#pragma once
#include "../shaders/PortDot.h"
#include "../shaders/tuned/TunedNetworks.h"
#include "../shaders/tuned/TunedUNetScale.h"
#include "../shaders/tuned/AcoUNet.h"
#include "Flow.h"
#include "UNetObjects.h"

namespace Aco22
{
    constexpr unsigned UNetLayerCount = 12;

    // The kernel of a layer, in waves of 32. scaled: the first and the last layer read and write the port's tensors,
    // as in a network at a reduced resolution. Without it those two have XeFG's textures, which no object has.
    // The up layers 7, 9 and 11 compute their input themselves, layer 5 takes the up pass' output.
    inline const PortUNetDotVariant* UNetVariant(unsigned layer, unsigned sizeClass, bool scaled)
    {
        if (layer >= UNetLayerCount || sizeClass >= 3)
            return nullptr;
        if (layer == 0)
            return scaled ? &TunedUNetScaleLayers[0][sizeClass].first : nullptr;
        // At 1440p the DXIL one has a separate up pass. The fused one of 1080p does without
        if (layer == 11)
            return scaled ? &TunedUNetScaleLayers[0][sizeClass == 1 ? 0 : sizeClass].last : nullptr;
        for (const auto& l : AcoDeepLayers)
            if (l.layer == layer)
                return &l.sizes[sizeClass];
        for (const auto& l : TunedUNetLayers)
            if (l.layer == layer)
                return &l.variant;
        return &PortUNetDotLayers[0][sizeClass][layer];
    }

    // x: UNetDotGroups' for the variant
    inline Grid UNetGrid(const PortUNetDotVariant& variant, unsigned x)
    {
        for (const auto& object : UNetObjects)
            if (object.spirv == variant.blob && object.threads == variant.LANES * variant.WAVES && x && x <= 65535)
                return { Flow::Legacy, object.threads, x, x, object.blocks, &object.image };
        return {};
    }

    // The constants of the U-Net's kernels, and what the objects' first instructions check: a group outside the grid
    // or other words here end it before it reads a descriptor
    inline void UNetWords(Table& table, const uint32_t (&constants)[12], unsigned groups)
    {
        std::memcpy(table.words, constants, sizeof(constants));
        table.words[12] = groups;
        table.words[13] = 0x58544632;
        table.words[14] = 0xBA75C819;
        table.words[15] = 0x079EFACE;
    }
}
