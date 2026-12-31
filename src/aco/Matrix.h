// Which GPUs have native objects: RDNA 2 (Flow.h, UNet.h) and, for their matrix units, RDNA 3 and 4 (Overclockers.h)
#pragma once
#include "DirectTargets.h"
#include <cstdint>

namespace Aco22
{
    // How a wave holds a matrix, which the kernels are written for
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
}
