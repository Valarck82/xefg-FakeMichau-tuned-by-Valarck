"""Rebuild TunedOpticalDxil.h, the native D3D12 versions of the kernels that build_optical.py builds for Vulkan (TunedNative.inl uses
them), from the same sources: glslang to SPIR-V, SPIRV-Cross to HLSL and dxc to DXIL, which it signs. The kernels' own files say nothing
of this: what D3D12 needs different is changed here.
python3 build_optical_dxil.py <spirv-cross> <dxc command>...

A kernel's root signature: its root constants, a table of one descriptor for each of the bindings that are XeFG's, in the order of the
array of bindings that goes with the blob, and a last table with all of the dll's own images and buffers, if it takes any, which are one
after another in the heap."""
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

here = Path(__file__).resolve().parent
spirv_cross, dxc = sys.argv[1], sys.argv[2:]

# name: source, defines, specialization constants, root constants, the dll's own images and buffers
MAPS, LIST, HUD, LAYER = [27, 28], [27, 28, 32], [27, 28, 32, 13], [27, 28, 32, 13, 2, 3, 4] # each starts as the one before
PLAIN, MASK, TOLD = "LIST=PlainTiles", "LIST=MaskTiles", "LIST=LayerTiles"
kernels = {
    "MotionMap": ("TunedMotionMap", ("OTHERS",), (0, 0, 0), 51, [31, 32]),
    "MotionMapNormal": ("TunedMotionMap", ("OTHERS",), (1, 0, 0), 51, [31, 32]),
    "MotionMapFull": ("TunedMotionMap", ("OTHERS",), (0, 1, 0), 51, [31, 32]),
    "MotionMapColumns": ("TunedMotionMap", ("OTHERS",), (0, 0, 1), 51, [31, 32]),
    "MotionMapDirect": ("TunedMotionMap", ("OTHERS", "DIRECT"), (0, 0, 0), 51, [31, 32]),
    "MotionMapNormalDirect": ("TunedMotionMap", ("OTHERS", "DIRECT"), (1, 0, 0), 51, [31, 32]),
    "MotionMapColumnsDirect": ("TunedMotionMap", ("OTHERS", "DIRECT"), (0, 0, 1), 51, [31, 32]),
    "WarpMap": ("TunedWarpMap", (), (), 32, MAPS),
    "WarpMapHdr": ("TunedWarpMap", ("HDR",), (), 32, MAPS),
    "MapComposition": ("TunedOptical", ("MAP",), (), 48, MAPS),
    "Quads": ("TunedCompositionQuads", (), (), 48, MAPS),
    "QuadsList": ("TunedCompositionQuads", (PLAIN,), (), 48, LIST),
    "QuadsHud": ("TunedCompositionQuads", ("HUD", MASK), (), 48, HUD),
    "QuadsLayer": ("TunedCompositionQuads", ("HUD", "LAYER", TOLD), (), 48, LAYER),
    "Sharp": ("TunedSharpQuads", (), (), 48, MAPS),
    "SharpList": ("TunedSharpQuads", (PLAIN,), (), 48, LIST),
    "SharpHud": ("TunedSharpQuads", ("HUD", MASK), (), 48, HUD),
    "SharpColumns": ("TunedSharpQuads", ("COLUMNS",), (), 48, MAPS),
    "SharpColumnsList": ("TunedSharpQuads", ("COLUMNS", PLAIN), (), 48, LIST),
    "SharpColumnsHud": ("TunedSharpQuads", ("COLUMNS", "HUD", MASK), (), 48, HUD),
    "SharpFull": ("TunedSharpQuads", ("FULL",), (0,), 48, MAPS),
    "SharpFullList": ("TunedSharpQuads", ("FULL", PLAIN), (0,), 48, LIST),
    "SharpFullHud": ("TunedSharpQuads", ("FULL", "HUD", MASK), (0,), 48, HUD),
    "SharpHudless": ("TunedSharpQuads", ("HUDLESS",), (), 48, MAPS),
    "SharpColumnsHudless": ("TunedSharpQuads", ("COLUMNS", "HUDLESS"), (), 48, MAPS),
    "SharpFullHudless": ("TunedSharpQuads", ("FULL", "HUDLESS"), (0,), 48, MAPS),
    "Splat": ("TunedSplat", (), (), 10, []),
    "SplatClear": ("TunedSplatClear", (), (), 2, []),
    "HudMask": ("TunedHud", ("SMALL",), (), 48, [8, 13, 14, 16, 32]),
    "HudTiles": ("TunedHudTiles", (), (), 48, [11, 15, 27, 32]),
    "HudGrow": ("TunedHudGrow", (), (), 48, [8, 11, 13, 14, 15, 32]),
    "HudNear": ("TunedHudNear", (), (), 48, [11, 13, 16, 32]),
    "HudLayer": ("TunedHudLayer", (), (), 48, [8, 11, 13, 14, 15, 16, 32, 33]),
}
# The ones that RDNA2 draws in waves of 32, faster there: another blob each, of Shader Model 6.6, which is the first one that can ask
WAVES_OF_32 = {"QuadsLayer", "Sharp", "SharpList", "SharpHud", "SharpColumns", "SharpColumnsList", "SharpColumnsHud", "SharpFull",
               "SharpFullList", "SharpFullHud", "SharpHudless", "SharpColumnsHudless", "SharpFullHudless"}
# XeFG's views of these are of structured buffers, the others' are raw. The first compositions' numbers for them
STRUCTURED = {5: "uint4", 6: "float4", 7: "float4"}


def run(*command, **more):
    result = subprocess.run([str(c) for c in command], capture_output=True, text=True, **more)
    if result.returncode:
        sys.exit(f"{command}\n{result.stdout}\n{result.stderr}")
    return result.stdout


def sources(text):
    """The integer dot product isn't in SPIRV-Cross's HLSL: a function, whose body is dxc's intrinsic afterwards"""
    return re.sub(r"spirv_instruction \(extensions = \[\"SPV_KHR_integer_dot_product\"\][^\n]*\n(uint \w+)\([^\n]*\);",
                  r"\1(uint a, uint b, uint packedFormat) { return a ^ b; }", text)


def to_hlsl(source, defines, words, own, folder):
    text = sources((here / (source + ".comp")).read_text())
    comp, spv = folder / (source + ".comp"), folder / "k.spv"
    comp.write_text(text)
    run("glslangValidator", "--quiet", "-V", "--target-env", "vulkan1.3", f"-I{here}", *(f"-D{d}" for d in defines), "-o", spv, comp)
    hlsl = run(spirv_cross, "--hlsl", "--shader-model", "64", spv)
    hlsl, dots = re.subn(r"(uint \w*[sS][dD]ot\w*\(uint (\w+), uint (\w+), uint \w+\)\n\{)[^}]*\}", r"\1\n    return uint(dot4add_i8packed(\2, \3, 0));\n}", hlsl)
    assert dots == ("dot_product" in (here / (source + ".comp")).read_text()), hlsl[:3000]
    hlsl, blocks = re.subn(r"^cbuffer (\w+)\n\{", r"cbuffer \1 : register(b0)\n{", hlsl, flags=re.M)
    assert blocks == 1, blocks
    for number, kind in STRUCTURED.items():
        found = re.search(rf"^ByteAddressBuffer (\w+) : register\(t{number}, space0\);$", hlsl, re.M)
        if found:
            name = found[1]
            hlsl = re.sub(rf"\b{name}\.Load<(uint|float)>\(", rf"\1At{name}(", hlsl)
            assert f"{name}.Load" not in hlsl
            hlsl = hlsl.replace(found[0], f"StructuredBuffer<{kind}> {name} : register(t{number}, space0);\n" + "\n".join(
                f"{t} {t}At{name}(uint at) {{ return as{t}({name}[at >> 4][(at >> 2) & 3]); }}" for t in ("uint", "float")))
    # The root signature
    found = {}
    for kind, number in re.findall(r": register\(([btus])(\d+)", hlsl):
        found[int(number), kind] = 1
    found.pop((0, "b"))
    table = lambda kind, number: {"b": "CBV(b{})", "t": "SRV(t{})", "u": "UAV(u{})"}[kind].format(number)
    outside, inside = [], {}
    for number, kind in sorted(found):
        if kind == "s":
            continue
        # An output of the dll's own has the number of something of XeFG's in another pass, never in its own
        (inside.__setitem__(number, kind) if number in own else outside.append((number, kind)))
    assert set(inside) == set(own), (inside, own)
    parts = [f"RootConstants(num32BitConstants={words}, b0)"]
    parts += [f"DescriptorTable({table(kind, number)})" for number, kind in outside]
    parts += ["DescriptorTable(" + ", ".join(f"{table(inside[number], number)}" for number in own) + ")"] if own else []
    parts += [f"StaticSampler(s{number}, filter = FILTER_MIN_MAG_LINEAR_MIP_POINT, addressU = TEXTURE_ADDRESS_CLAMP, "
              "addressV = TEXTURE_ADDRESS_CLAMP, addressW = TEXTURE_ADDRESS_CLAMP)" for number, kind in sorted(found) if kind == "s"]
    assert words + len(outside) + 1 <= 64, (words, len(outside))
    hlsl, mains = re.subn(r"^\[numthreads", '[RootSignature("' + ", ".join(parts) + '")]\n[numthreads', hlsl, flags=re.M)
    assert mains == 1
    return hlsl, [number for number, _ in outside], [number | (128 if inside[number] == "u" else 0) for number in own]


def build(name, source, defines, constants, words, own):
    """The lines of the header for a kernel"""
    with tempfile.TemporaryDirectory(dir=".") as directory:
        folder = Path(directory)
        hlsl, xefg, mine = to_hlsl(source, defines, words, own, folder)

        def compiled(text, model):
            (folder / "k.hlsl").write_text(text)
            # Without that one, a * b * c is worked out in the order XeFG's shaders do. In another one a pixel right between two motion
            # vectors, which a size of 1.5 times theirs has all over it, takes the one that XeFG doesn't
            run(*dxc, "-nologo", "-T", model, "-E", "main", "-O3", "-HV", "2021", "-Qstrip_debug", "-Qstrip_reflect",
                "-opt-disable", "aggressive-reassociation",
                "-Wno-ignored-attributes", "-Wno-ambig-lit-shift",
                *(f"-DSPIRV_CROSS_CONSTANT_ID_{i}={'true' if c else 'false'}" for i, c in enumerate(constants)),
                "-Fo", "k.dxil", "k.hlsl", cwd=folder)
            blob = (folder / "k.dxil").read_bytes()
            assert blob[:4] == b"DXBC" and any(blob[4:20]), "not signed"
            return blob

        blobs = {"": compiled(hlsl, "cs_6_4")}
        if name in WAVES_OF_32:
            blobs["Wave32"] = compiled(hlsl.replace("\n[numthreads", "\n[WaveSize(32)]\n[numthreads"), "cs_6_6")
    lines = []
    for suffix, blob in blobs.items():
        lines.append(f"inline constexpr uint8_t Native{name}{suffix}Dxil[] = {{")
        lines += ["\t" + ",".join(str(b) for b in blob[i:i + 32]) + "," for i in range(0, len(blob), 32)]
        lines.append("};")
    lines.append(f"inline constexpr uint8_t Native{name}Xefg[] = {{ {', '.join(map(str, xefg)) or '0'} }}, "
                 f"Native{name}Own[] = {{ {', '.join(map(str, mine)) or '0'} }};")
    lines.append(f"inline constexpr NativeKernel Native{name}{{ {{ Native{name}Dxil, sizeof(Native{name}Dxil) }}, Native{name}Xefg, "
                 f"{len(xefg)}, Native{name}Own, {len(mine)}, {words}"
                 + (f", {{ Native{name}Wave32Dxil, sizeof(Native{name}Wave32Dxil) }}" if "Wave32" in blobs else "") + " };")
    return lines + [""]


with ThreadPoolExecutor(4) as pool:
    built = list(pool.map(lambda item: build(item[0], *item[1]), kernels.items()))
lines = ["// Generated by build_optical_dxil.py from the .comp files here", ""] + [line for kernel in built for line in kernel]
lines += ["inline constexpr const NativeKernel* NativeKernels[] = { " + ", ".join(f"&Native{name}" for name in kernels) + " };",
          "inline constexpr const char* NativeNames[] = { " + ", ".join(f'"{name}"' for name in kernels) + " };", ""]
(here / "TunedOpticalDxil.h").write_text("\n".join(lines), encoding="ascii", newline="\n")
