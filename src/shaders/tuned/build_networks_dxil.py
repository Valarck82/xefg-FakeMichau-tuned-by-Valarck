#!/usr/bin/env python3
"""valarck: builds TunedNetworksDxil.h, TunedNetworks.h's kernels (the Faster networks option) for native D3D12:
the same defines, which come from there, on upstream's PortConvDot.hlsl and PortUNetConvDot.hlsl instead of their .comp twins, with
build_networks.py's changes to the U-Net's in HLSL. They write the same bytes as the ones they replace.

Usage: build_networks_dxil.py <dxc command>...
A dxc that signs, with Shader Model 6.6. The U-Net's up layers take 16 bit integers.
"""
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

here = Path(__file__).resolve().parent
shaders, dxc = here.parent, sys.argv[1:]

# TunedUNetQuads.glsl in HLSL
FUNCTIONS = """\
#define QUADS_X (SW / 2)
#define QUADS (QUADS_X * (SH / 2))

// A dword's bytes 0 and 2, or 1 and 3, signed
int16_t2 Halves(uint v) { return int16_t2(int16_t(v & 0xFFFF), int16_t(v >> 16)); }
int16_t2 Even(uint v) { return Halves(v << 8) >> int16_t(8); }
int16_t2 Odd(uint v) { return Halves(v) >> int16_t(8); }
uint Whole(int16_t2 v) { return uint(uint16_t(v.x)) | uint(uint16_t(v.y)) << 16; }

// skip + sum / 16, clamped. The division rounds toward 0 (C's, XeFG's): the sum is within -2048 .. 2032, so the top 4 bits
// of a negative one are the 15 to add to it
int16_t2 Add(int16_t2 skip, int16_t2 sum)
{
	return clamp(skip + ((sum + int16_t2(uint16_t2(sum) >> uint16_t(12))) >> int16_t(4)), int16_t(0), int16_t(127));
}
"""
MAIN = """\
	// The tile's input pixels, rows ty0 - 1 .. ty0 + TILE_H, columns tx0 - 1 .. tx0 + TILE_W, 0 outside
	const bool border = tx0 == 0 || ty0 == 0 || tx0 + TILE_W >= W || ty0 + TILE_H >= H;
	[loop] for (uint i = tid; i < CB * QUADS; i += THREADS)
	{
		const uint cb = i / QUADS, quad = i % QUADS, sx = quad % QUADS_X * 2, sy = quad / QUADS_X * 2;
		// The rows past the image aren't used: the clamp only keeps their reads inside the buffers
		const int2 first = int2(tx0 + sx, ty0 + sy) - 1, at = int2(first.x, min(first.y, int(H)));
		const uint low = (cb * inHB + uint((at.y >> 1) + 1)) * inWP + uint((at.x >> 1) + 1);
		const uint4 a = InAt(low), b = InAt(low + 1), c = InAt(low + inWP), d = InAt(low + inWP + 1);
		uint4 skip[4], o[4];
		[unroll] for (uint p = 0; p < 4; p++)
#if SKIP_TEX
			skip[p] = InTex.Load(int3(at + int2(p & 1, p >> 1), 0));
#else
			skip[p] = Skip.Load4(((cb * skipHB + uint(at.y + 1) + (p >> 1)) * skipWP + uint(at.x + 1) + (p & 1)) * 16);
#endif
		[unroll] for (uint k = 0; k < 4; k++)
		{
			int16_t2 even[4];
			[unroll] for (uint l = 0; l < 2; l++)
			{
				const int16_t2 A = l == 0 ? Even(a[k]) : Odd(a[k]), B = l == 0 ? Even(b[k]) : Odd(b[k]);
				const int16_t2 C = l == 0 ? Even(c[k]) : Odd(c[k]), D = l == 0 ? Even(d[k]) : Odd(d[k]);
				const int16_t w = int16_t(3);
				const int16_t2 ab = A * w + B, ba = B * w + A, cd = C * w + D, dc = D * w + C;
				const int16_t2 sums[4] = { ab * w + cd, ba * w + dc, cd * w + ab, dc * w + ba };
				[unroll] for (uint p = 0; p < 4; p++)
					if (l == 0)
						even[p] = Add(Even(skip[p][k]), sums[p]);
					else
						o[p][k] = Whole(even[p]) | Whole(Add(Odd(skip[p][k]), sums[p])) << 8;
			}
		}
		if (border)
			[unroll] for (uint p = 0; p < 4; p++)
			{
				const int2 pixel = first + int2(p & 1, p >> 1);
				if (any(pixel < 0) || any(pixel >= int2(W, H)))
					o[p] = uint4(0, 0, 0, 0);
			}
		[unroll] for (uint p = 0; p < 4; p++)
			Stage[(cb * SH + sy + (p >> 1)) * SW + sx + (p & 1)] = o[p];
	}
"""


def between(text, start, end, new):
    """text with what goes from start to just before end replaced, both found once"""
    assert text.count(start) == 1, start
    i = text.index(start)
    return text[:i] + new + text[text.index(end, i):]


def faster_unet():
    text = (shaders / "PortUNetConvDot.hlsl").read_text()
    text = between(text, "int4 Bytes(uint v)", "#endif\n\n#if KP > 1", FUNCTIONS)
    text = between(text, "\t// The tile's input pixels, rows ty0 - 1", "\tGroupMemoryBarrierWithGroupSync();\n#define TAP_T uint", MAIN)
    # LO and 127 are whole numbers, so the clamp gives the same before the conversion, which rounds toward 0
    text = between(text, "\tconst float f = float(s) * asfloat(Scale", "}\n\n#if IN_TEX", """\
	const float f = clamp(float(s) * asfloat(Scale.Load(oc * 4)) + asfloat(Bias.Load(oc * 4)), float(LO), 127.0);
#if LO < 0
	return uint(int(f)) & 0xFF;
#else
	return uint(f);
#endif
""")
    # Reads outside XeFG's input texture give 0 by themselves
    text = between(text, "\t// The patch's columns and rows clamped into the texture", "#define TAP_T int2\n#define TAP_OFFSET(tap) int2(0, 0)",
                   "")
    return between(text, "#define ACT(e, off, blk) select(and(colIn", "#elif IN_TEX\n",
                   "#define ACT(e, off, blk) (InTex.Load(int3(base[e], 0)) + 0x80808080u)\n")


def compiled(kernel):
    source, defines, _ = kernel
    text = faster_unet() if source == "PortUNetConvDot" else (shaders / f"{source}.hlsl").read_text()
    with tempfile.TemporaryDirectory(dir=".") as directory:
        folder = Path(directory)
        (folder / "k.hlsl").write_text(text)
        subprocess.run([*dxc, "-nologo", "-T", "cs_6_6", "-E", "main", "-O3", "-HV", "2021", "-enable-16bit-types", "-Qstrip_debug",
                        "-Qstrip_reflect", *defines.split(), "-Fo", "k.dxil", "k.hlsl"], cwd=folder, check=True)
        blob = (folder / "k.dxil").read_bytes()
    assert blob[:4] == b"DXBC" and any(blob[4:20]), "not signed"
    return blob


header = (here / "TunedNetworks.h").read_text()
kernels = re.findall(r"^// (\w+)\.comp ([^\n]*)\nalignas\(4\) inline constexpr uint8_t (\w+)\[\]", header, re.M)
assert len(kernels) == 7, len(kernels)
with ThreadPoolExecutor(4) as pool:
    blobs = list(pool.map(compiled, kernels))

lines = ["// Generated by build_networks_dxil.py from upstream's PortUNetConvDot.hlsl and PortConvDot.hlsl, don't edit.",
         "// TunedNetworks.h's kernels for native D3D12", "#pragma once", '#include "TunedNetworks.h"', ""]
for (source, defines, name), blob in zip(kernels, blobs):
    lines += [f"// {source}.hlsl {defines}", f"alignas(4) inline constexpr uint8_t {name}Dxil[] = {{"]
    lines += ["\t" + ",".join(map(str, blob[i:i + 48])) + "," for i in range(0, len(blob), 48)] + ["};", ""]
for start, new in (("inline constexpr TunedUNetLayer TunedUNetLayers[] = {", "inline constexpr TunedUNetLayer TunedUNetDxilLayers[] = {"),
                   ("inline constexpr PortDotConv TunedFlowConvs[3] = {", "inline constexpr PortDotConv TunedFlowDxilConvs[3] = {")):
    table = header[header.index(start):]
    table = table[len(start):table.index("};")]
    lines += [new + re.sub(r"(\{ |sizeof\()(Tuned\w+)", r"\1\2Dxil", table) + "};", ""]
(here / "TunedNetworksDxil.h").write_text("\n".join(lines), newline="\n")
print(", ".join(f"{name} {len(blob)}" for (_, _, name), blob in zip(kernels, blobs)))
