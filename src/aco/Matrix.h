// RDNA 3 and 4 on native D3D12: the port's cooperative matrix kernels for Vulkan compiled by ACO (MatrixObjects.h), for the tensors, the
// weights and the constants that the AMD intrinsics' DXIL kernels have. How such an object is built for these GPUs follows Overclockers'
// XeFG-Native-ACO (https://github.com/Overclockers/XeFG-Native-ACO), made from FakeMichau's dlssg-to-xefg. The kernels are FakeMichau's
#pragma once
#include "../shaders/PortCoopRdna3.h"
#include "../shaders/tuned/TunedUNetWmma.h"
#include "MatrixObjects.h"
#include "UNet.h"
#include <algorithm>
#include <span>

namespace Aco22
{
    // How an invocation's accumulator elements lie, which the kernels are written for
    enum class Matrices : unsigned char { None, Rdna3, Rdna4 };

    // Only the real kernel PCI IDs are eligible, never an adapter name or an override.
    struct Target
    {
        const unsigned char* object = nullptr; // RDNA 2's flow kernel
        const char* name = nullptr;
        unsigned char machine = 0; // in an object's ELF header, 0: none runs on this GPU
        Matrices matrices = Matrices::None;
        uint32_t Format() const // Table::format
        {
            // GFX11 has no RESOURCE_LEVEL. GFX12: COMPRESSION_EN without WRITE_COMPRESS_ENABLE, right whether the driver compresses a
            // buffer's memory or not
            return matrices == Matrices::None ? 0x31016FACu : matrices == Matrices::Rdna3 ? 0x30016FACu : 0x32016FACu;
        }
    };
    constexpr Target Select(unsigned ids)
    {
        if ((ids >> 16) != 0x1002) return {};
        switch (ids & 0xffff)
        {
        case 0x73a1: case 0x73a2: case 0x73a3: case 0x73a5:
        case 0x73ab: case 0x73ae: case 0x73af: case 0x73bf: return {gfx1030,"gfx1030",gfx1030[48]};
        case 0x73c3: case 0x73ce: case 0x73df: return {upload,"gfx1031",upload[48]};
        case 0x73e0: case 0x73e1: case 0x73e3: case 0x73ef: case 0x73ff: return {gfx1032,"gfx1032",gfx1032[48]};
        case 0x163f: case 0x1435: return {gfx1033,"gfx1033",gfx1033[48]};
        case 0x7421: case 0x7422: case 0x7423: case 0x7424: case 0x743f: return {gfx1034,"gfx1034",gfx1034[48]};
        case 0x1681: return {gfx1035,"gfx1035",gfx1035[48]};
        case 0x164e: case 0x13c0: case 0x1506: return {gfx1036,"gfx1036",gfx1036[48]};
        // Navi 31, 32 and 33 and the integrated ones of RDNA 3. Not RDNA 3.5
        case 0x7448: case 0x7449: case 0x744a: case 0x744c: case 0x745e: return {nullptr,"gfx1100",0x41,Matrices::Rdna3};
        case 0x7460: case 0x7461: case 0x7470: case 0x747e: return {nullptr,"gfx1101",0x46,Matrices::Rdna3};
        case 0x7480: case 0x7481: case 0x7483: case 0x7489: case 0x7499: return {nullptr,"gfx1102",0x47,Matrices::Rdna3};
        case 0x15bf: case 0x15c8: case 0x1900: case 0x1901: return {nullptr,"gfx1103",0x44,Matrices::Rdna3};
        default: break;
        }
        // Navi 44 and 48, as WaveMatrix has them
        const unsigned id = ids & 0xffff;
        if (id >= 0x7590 && id <= 0x759f) return {nullptr,"gfx1200",0x48,Matrices::Rdna4};
        if (id >= 0x7550 && id <= 0x755f) return {nullptr,"gfx1201",0x4e,Matrices::Rdna4};
        return {};
    }
    static_assert(Select(0x100273df).object==upload && Select(0x100273bf).object==gfx1030);
    static_assert(!Select(0x100273f0).machine && !Select(0x10de73df).machine && !Select(0).machine);

    // A kernel and the defines that its dispatch depends on
    struct MatrixKernel
    {
        const uint8_t* blob = nullptr;
        uint32_t MT = 0, NT = 0, WAVES = 0, KSPLIT = 1;
        bool fused = false; // an up layer that computes its input itself
    };

    // Of the layers 2 .. 7 of the coarse net (wide: 224 channels) or of the refinement one (64)
    inline MatrixKernel MatrixConv(Matrices matrices, bool wide, unsigned sizeClass)
    {
        if (matrices == Matrices::None || sizeClass >= 3)
            return {};
        const bool old = matrices == Matrices::Rdna3;
        // RDNA 4's at 4K has no object, ACO ran out of registers with its tiles
        const auto& c = (old ? PortCoopRdna3Convs : PortCoopConvs)[wide ? 0 : 2][!old && wide && sizeClass == 2 ? 1 : sizeClass];
        return { c.blob, c.MT, c.NT, c.WAVES, c.KSPLIT, false };
    }

    // Of a U-Net's layer. scaled: a network at a reduced resolution, whose first and last layer work on the port's tensors. The last one
    // is layer 9's kernel of fullClass, the size class of the whole resolution, as in RecordUNet. Unscaled those two have XeFG's
    // textures, which no object has
    inline MatrixKernel MatrixUNet(Matrices matrices, unsigned layer, unsigned sizeClass, unsigned fullClass, bool scaled)
    {
        if (matrices == Matrices::None || layer >= UNetLayerCount || sizeClass >= 3 || fullClass >= 3)
            return {};
        const bool old = matrices == Matrices::Rdna3;
        if (layer == 0) // build_unet_wmma.py's tiles
            return scaled ? MatrixKernel{ old ? TunedUNetFirstCoopRdna3 : TunedUNetFirstCoop, 2, 1, 2, 1, false } : MatrixKernel{};
        if (layer == UNetLayerCount - 1 && !scaled)
            return {};
        const auto& sizes = old ? PortUNetCoopRdna3Layers : PortUNetCoopLayers;
        const auto& v = layer == UNetLayerCount - 1 ? sizes[fullClass][9] : sizes[sizeClass][layer];
        return { v.blob, v.MT, v.NT, v.WAVES, 1, v.fused };
    }

    // units: positions of a kernel's tiles in the image, unitsX * unitsY or unitsX * H of the constants
    inline Grid MatrixGrid(const Target& target, const MatrixKernel& kernel, uint64_t units, Flow kind = Flow::Legacy)
    {
        const auto find = [&](std::span<const UNetObject> objects) -> Grid
            {
                const uint64_t perGroup = kernel.WAVES / kernel.KSPLIT, x = (units + perGroup - 1) / perGroup;
                // A kernel can have two objects, for chips that don't share their code
                for (const auto& object : objects)
                    if (object.spirv == kernel.blob && object.threads == 32 * kernel.WAVES && x && x <= 65535 &&
                        std::ranges::any_of(object.image.targets, [&](const FlowTarget& t) { return t.machine == target.machine; }))
                        return { kind, object.threads, unsigned(x), unsigned(x), object.blocks, &object.image };
                return {};
            };
        return !kernel.blob ? Grid{} : target.matrices == Matrices::Rdna3 ? find(Rdna3Objects) : find(Rdna4Objects);
    }

    // As RecordConv's units, of a flow net's output of width x height
    inline uint32_t MatrixUnitsX(const MatrixKernel& kernel, uint32_t width) { return ((width + 15) / 16 + kernel.MT - 1) / kernel.MT; }

    // As RecordUNet's, of an output of width x height
    struct MatrixUnits { uint32_t x, y; };
    inline MatrixUnits UNetMatrixUnits(const MatrixKernel& kernel, bool pool, uint32_t width, uint32_t height)
    {
        const uint32_t tiles = ((pool ? 2 * width : width) + 15) / 16;
        if (pool)
            return { tiles, height };
        return kernel.fused ? MatrixUnits{ tiles, (height + kernel.MT - 1) / kernel.MT } :
            MatrixUnits{ (tiles + kernel.MT - 1) / kernel.MT, height };
    }
}
