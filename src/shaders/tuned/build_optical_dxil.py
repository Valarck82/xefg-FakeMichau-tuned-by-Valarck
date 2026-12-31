"""Rebuild TunedOpticalDxil.h, the native D3D12 versions of the kernels that build_optical.py builds for Vulkan (TunedNative.inl uses
them), from the same sources: glslang to SPIR-V, SPIRV-Cross to HLSL and dxc to DXIL, which it signs. The kernels' own files say nothing
of this: what D3D12 needs different is changed here.
python3 build_optical_dxil.py <spirv-cross> <dxc command>...

A kernel's root signature: its root constants (PACKED), a table of one descriptor for each of the bindings that are XeFG's, in the order of the
array of bindings that goes with the blob, and a last table with all of the dll's own images and buffers, if it takes any, which are one
after another in the heap."""
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import static_tables

here = Path(__file__).resolve().parent
spirv_cross, dxc = sys.argv[1], sys.argv[2:]

# name: source, defines, specialization constants, root constants, the dll's own images and buffers
MAPS, LIST, BARE, SWAY = [27, 28], [27, 28, 32], [27, 28, 32, 3, 4], [27, 28, 32, 3, 4, 13] # each starts as the one before
PLAIN, MASK, TOLD, READ = "LIST=PlainTiles", "LIST=MaskTiles", "LIST=LayerTiles", "LIST=ReadTiles"
kernels = {
    "MotionMap": ("TunedMotionMap", ("OTHERS",), (0, 0, 0), 51, [31, 32]),
    "MotionMapNormal": ("TunedMotionMap", ("OTHERS",), (1, 0, 0), 51, [31, 32]),
    "MotionMapFull": ("TunedMotionMap", ("OTHERS",), (0, 1, 0), 51, [31, 32]),
    "MotionMapColumns": ("TunedMotionMap", ("OTHERS",), (0, 0, 1), 51, [31, 32]),
    "MotionMapDirect": ("TunedMotionMap", ("OTHERS", "DIRECT"), (0, 0, 0), 51, [31, 32]),
    "MotionMapNormalDirect": ("TunedMotionMap", ("OTHERS", "DIRECT"), (1, 0, 0), 51, [31, 32]),
    "MotionMapColumnsDirect": ("TunedMotionMap", ("OTHERS", "DIRECT"), (0, 0, 1), 51, [31, 32]),
    "MotionMapGrouped": ("TunedMotionMap", ("OTHERS", "GROUPED"), (0, 0, 0), 51, [31, 32]),
    "MotionMapNormalGrouped": ("TunedMotionMap", ("OTHERS", "GROUPED"), (1, 0, 0), 51, [31, 32]),
    "MotionMapColumnsGrouped": ("TunedMotionMap", ("OTHERS", "GROUPED"), (0, 0, 1), 51, [31, 32]),
    "WarpMap": ("TunedWarpMap", (), (), 32, MAPS),
    "WarpMapHdr": ("TunedWarpMap", ("HDR",), (), 32, MAPS),
    "MapComposition": ("TunedOptical", ("MAP",), (), 48, MAPS),
    "Quads": ("TunedCompositionQuads", (), (), 48, MAPS),
    "QuadsList": ("TunedCompositionQuads", (PLAIN,), (), 48, LIST),
    "QuadsMade": ("TunedCompositionQuads", ("BARE", "MADE", TOLD), (), 48, BARE),
    "QuadsBare": ("TunedCompositionQuads", ("BARE", TOLD), (), 48, BARE),
    "QuadsReads": ("TunedCompositionQuads", ("BARE", "READS", READ), (), 48, BARE),
    "QuadsReadsMade": ("TunedCompositionQuads", ("BARE", "MADE", "READS", READ), (), 48, BARE),
    "QuadsSway": ("TunedCompositionQuads", ("BARE", "SWAY", MASK), (), 48, SWAY),
    "QuadsDrawn": ("TunedCompositionQuads", ("BARE", "DRAWN", "LIST=DrawnTiles"), (), 48, BARE),
    "QuadsMarks": ("TunedCompositionQuads", ("BARE", "DRAWN", "MARKS", "LIST=MarkTiles"), (), 48, LIST),
    "Sharp": ("TunedSharpQuads", (), (), 48, MAPS),
    "SharpList": ("TunedSharpQuads", (PLAIN,), (), 48, LIST),
    "SharpColumns": ("TunedSharpQuads", ("COLUMNS",), (), 48, MAPS),
    "SharpColumnsList": ("TunedSharpQuads", ("COLUMNS", PLAIN), (), 48, LIST),
    "SharpFull": ("TunedSharpQuads", ("FULL",), (0,), 48, MAPS),
    "SharpFullList": ("TunedSharpQuads", ("FULL", PLAIN), (0,), 48, LIST),
    "SharpHudless": ("TunedSharpQuads", ("HUDLESS",), (), 48, MAPS),
    "SharpColumnsHudless": ("TunedSharpQuads", ("COLUMNS", "HUDLESS"), (), 48, MAPS),
    "SharpFullHudless": ("TunedSharpQuads", ("FULL", "HUDLESS"), (0,), 48, MAPS),
    "Splat": ("TunedSplat", (), (), 10, []),
    "SplatClear": ("TunedSplatClear", (), (), 2, []),
    "HudMask": ("TunedHud", ("SMALL",), (), 48, [8, 13, 14, 16, 32]),
    "HudTilesBare": ("TunedHudTiles", ("BARE",), (), 48, [8, 9, 13, 15, 27, 28, 32]),
    "HudBare": ("TunedHudBare", (), (), 48, [3, 4, 11, 14, 16, 32]),
    "HudDrawn": ("TunedHudDrawn", (), (), 48, [27, 28, 32, 4, 3]),
    "HudShow": ("TunedHudShow", (), (), 16, [32, 3, 4]),
    "SwayCoarse": ("TunedHudSway", ("COARSE",), (), 48, [8, 9, 14, 27, 28, 32]),
    "SwayFine": ("TunedHudSway", ("FINE",), (), 48, [3, 4, 8, 9, 13, 14, 15, 32]),
    "SwaySpread": ("TunedHudSway", ("SPREAD",), (), 48, [13, 14, 15, 32]),
    "HudGrow": ("TunedHudGrow", (), (), 48, [8, 11, 13, 14, 15, 32]),
    "HudNear": ("TunedHudNear", (), (), 48, [11, 13, 16, 32]),
    "HudLayer": ("TunedHudLayer", (), (), 48, [8, 11, 13, 14, 15, 16, 32, 33]),
    "HudMadeRaw": ("TunedHudMade", ("RAW",), (), 48, [14]),
    "HudMade": ("TunedHudMade", (), (), 48, [9, 10, 14, 15, 32, 33]),
    "HudMadeOlder": ("TunedHudMade", ("FIX",), (), 48, [8, 9, 10, 14, 15, 32, 33]),
    "HudBareMade": ("TunedHudBare", ("MADE",), (), 48, [2, 3, 4, 11, 14, 16, 32]),
}
# The ones that RDNA2 draws in waves of 32, faster there: another blob each, of Shader Model 6.6, which is the first one that can ask
WAVES_OF_32 = {"QuadsMade", "QuadsBare", "QuadsReads", "QuadsReadsMade", "QuadsSway", "QuadsDrawn", "QuadsMarks", "Sharp", "SharpList", "SharpColumns", "SharpColumnsList", "SharpFull", "SharpFullList",
               "SharpHudless", "SharpColumnsHudless", "SharpFullHudless"}
# The ones that take only the root constants that they read, one after another. A root signature may be of 64 DWORDs, but on an RTX 3080 a
# game (STALKER 2) had a device that refused MapComposition's, with all of them, and took these others' of 61 and 62
PACKED = {"TunedOptical", "TunedCompositionQuads", "TunedSharpQuads"}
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


def words_read(blob, folder):
    """The root constants that a kernel reads"""
    (folder / "r.dxil").write_bytes(blob)
    text = run(*dxc, "-dumpbin", "r.dxil", cwd=folder)
    rows = dict(re.findall(r"(%\S+) = call \S+ @dx\.op\.cbufferLoadLegacy\S*\(i32 59, \S+ %\S+, i32 (\d+)\)", text))
    assert len(rows) == len(re.findall(r"call \S+ @dx\.op\.cbufferLoad", text)), "root constants by an index"
    return sorted({int(rows[value]) * 4 + int(i) for value, i in re.findall(r"extractvalue %dx\.types\.CBufRet\S* (%\S+), (\d)", text)})


def packed(hlsl, words, read):
    """The kernel with only those root constants, put together where they are used, so that the math doesn't change: dxc orders it by where
    its values are loaded. Nobody reads the others, 0"""
    block = re.search(r"^cbuffer \w+ : register\(b0\)\n\{\n(.*?)\n\};", hlsl, re.M | re.S)
    fields = re.findall(r"^\s+(\w+)4 (\w+)(?:\[(\d+)\])? : packoffset\(c(\d+)\);$", block[1], re.M)
    assert len(fields) == block[1].count(";") and sum(int(count or 1) for _, _, count, _ in fields) * 4 == words
    scalars, whole = [], []
    for kind, name, count, row in fields:
        for i in range(int(count or 1)):
            at = [f"{name}{i}{c}" for c in "xyzw"]
            for c in range(4):
                word = (int(row) + i) * 4 + c
                if word in read:
                    scalars.append(f"    {kind} {at[c]} : packoffset(c{read.index(word) // 4}.{'xyzw'[read.index(word) % 4]});")
                else:
                    at[c] = "0"
            whole.append(f"#define {name}{i} {kind}4({', '.join(at)})")
        hlsl = re.sub(rf"\b{name}\[(\d)\]" if count else rf"\b{name}\b", lambda m: name + (m[1] if count else "0"), hlsl.replace(block[0], "BLOCK"))
        hlsl = hlsl.replace("BLOCK", block[0])
        assert not count or not re.search(rf"\b{name}\b", hlsl.replace(block[0], "")), f"{name} by an index"
    hlsl = hlsl.replace(block[0], "cbuffer PackedParams : register(b0)\n{\n" + "\n".join(scalars) + "\n};\n" + "\n".join(whole))
    return hlsl.replace(f"num32BitConstants={words}", f"num32BitConstants={len(read)}")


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

        blobs, read = {"": compiled(hlsl, "cs_6_4")}, []
        if source in PACKED:
            read = words_read(blobs[""], folder)
            hlsl = packed(hlsl, words, read)
            words = len(read)
            blobs = {"": compiled(hlsl, "cs_6_4")}
            assert words_read(blobs[""], folder) == list(range(words))
        assert words + len(xefg) + bool(mine) <= 60, name
        if name in WAVES_OF_32:
            blobs["Wave32"] = compiled(hlsl.replace("\n[numthreads", "\n[WaveSize(32)]\n[numthreads"), "cs_6_6")
    lines = []
    for suffix, blob in blobs.items():
        lines.append(f"inline constexpr uint8_t Native{name}{suffix}Dxil[] = {{")
        lines += ["\t" + ",".join(str(b) for b in blob[i:i + 32]) + "," for i in range(0, len(blob), 32)]
        lines.append("};")
    lines.append(f"inline constexpr uint8_t Native{name}Xefg[] = {{ {', '.join(map(str, xefg)) or '0'} }}, "
                 f"Native{name}Own[] = {{ {', '.join(map(str, mine)) or '0'} }}"
                 + (f", Native{name}Words[] = {{ {', '.join(map(str, read))} }}" if read else "") + ";")
    lines.append(f"inline constexpr NativeKernel Native{name}{{ {{ Native{name}Dxil, sizeof(Native{name}Dxil) }}, Native{name}Xefg, "
                 f"{len(xefg)}, Native{name}Own, {len(mine)}, {words}"
                 + (f", {{ Native{name}Wave32Dxil, sizeof(Native{name}Wave32Dxil) }}" if "Wave32" in blobs else ", {}" if read else "")
                 + (f", Native{name}Words" if read else "") + " };")
    return lines + [""] + (static_tables.lines(name, blobs[""]) if name in static_tables.KERNELS else [])


with ThreadPoolExecutor(4) as pool:
    built = list(pool.map(lambda item: build(item[0], *item[1]), kernels.items()))
lines = ["// Generated by build_optical_dxil.py from the .comp files here", ""] + [line for kernel in built for line in kernel]
names = [n for name in kernels for n in ([name, name + "Static"] if name in static_tables.KERNELS else [name])]
lines += ["inline constexpr const NativeKernel* NativeKernels[] = { " + ", ".join(f"&Native{name}" for name in names) + " };",
          "inline constexpr const char* NativeNames[] = { " + ", ".join(f'"{name}"' for name in names) + " };", ""]
(here / "TunedOpticalDxil.h").write_text("\n".join(lines), encoding="ascii", newline="\n")
