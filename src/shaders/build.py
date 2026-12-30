"""Compiles the dll's own shaders into headers: python src/shaders/build.py. The cs_6_6 shaders need dxc on PATH (e.g.
the Vulkan SDK's), the Shader Model 6.10 LinAlg ones DXC 1.10.2611 or newer in DXC_SM610 (path to its dxc.exe), the
Vulkan ones (PortCoop*.h, PortDot.h) glslang and spirv-opt on PATH. The headers are committed, so building the dll doesn't
need any of them.

build.py --extract <header> <folder> writes a header's blobs as files."""
import os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor

here = os.path.dirname(os.path.abspath(__file__))
sm610 = os.environ.get("DXC_SM610")

# The port's 3x3 convs of the coarse flow net, per size class of its 1/64 tensors (see NetworkPort.cpp): small ones
# split K over 3 waves, measured best per output resolution on an RX 9070 XT (1080p, 1440p, 4K)
port_configs = {
    "Small": ("-DMT=2 -DNT=2 -DWAVES=6 -DKSPLIT=3", "-DMT=2 -DNT=2 -DWAVES=6 -DKSPLIT=3"),
    "Medium": ("-DMT=1 -DNT=2 -DWAVES=4 -DKSPLIT=1", "-DMT=1 -DNT=2 -DWAVES=4 -DKSPLIT=1"),
    "Large": ("-DMT=2 -DNT=2 -DWAVES=8 -DKSPLIT=1", "-DMT=2 -DNT=2 -DWAVES=2 -DKSPLIT=1"),  # AGS, LinAlg
}
port_layers = {
    "Stride2In112": "-DCIN=112 -DCOUT=224 -DSTRIDE=2 -DBATCH=3",
    "In224": "-DCIN=224 -DCOUT=224 -DSTRIDE=1 -DBATCH=2",
}
# The refinement flow net's: 20336 (stride 2, 32 -> 64) and 20832 (64 -> 64) per size class of its 1/16 tensors,
# (AGS, LinAlg) measured best at 1080p, 1440p, 4K
refine_configs = {
    "Stride2In32": ("-DCIN=32 -DCOUT=64 -DSTRIDE=2 -DBATCH=2", {
        "Small": ("-DMT=2 -DNT=1 -DWAVES=2", "-DMT=1 -DNT=2 -DWAVES=2"),
        "Medium": ("-DMT=2 -DNT=2 -DWAVES=2", "-DMT=2 -DNT=2 -DWAVES=2"),
        "Large": ("-DMT=1 -DNT=4 -DWAVES=2", "-DMT=1 -DNT=2 -DWAVES=2"),
    }),
    "In64": ("-DCIN=64 -DCOUT=64 -DSTRIDE=1 -DBATCH=2", {
        "Small": ("-DMT=2 -DNT=1 -DWAVES=2", "-DMT=2 -DNT=1 -DWAVES=2"),
        "Medium": ("-DMT=2 -DNT=2 -DWAVES=2", "-DMT=1 -DNT=2 -DWAVES=4"),
        "Large": ("-DMT=2 -DNT=2 -DWAVES=2", "-DMT=1 -DNT=2 -DWAVES=2"),
    }),
}


# LinAlg's 16x32x8 kernels (LINALG 2, NVIDIA) per layer at 1080p, 1440p, 4K: MT/NT/WAVES/KSPLIT/BATCH, measured best
# (dev/la_sweep), a little off it where the best needs all 32 KB of group memory. Per tuning (WaveMatrix::LinAlgTuning):
# "" on an RTX 3080 Ti, "Rtx50" on an RTX 5090 D, which splits K over waves where the older card doesn't.
# NetworkPort.cpp's Config has the same
k32_layers = {"Stride2In112": "-DCIN=112 -DCOUT=224 -DSTRIDE=2", "In224": "-DCIN=224 -DCOUT=224 -DSTRIDE=1",
              "Stride2In32": "-DCIN=32 -DCOUT=64 -DSTRIDE=2", "In64": "-DCIN=64 -DCOUT=64 -DSTRIDE=1"}
k32_convs = {
    "": {
        "Stride2In112": ["2/2/6/3/2", "1/2/4/1/1", "4/2/2/1/2"],
        "In224": ["2/2/6/3/1", "1/2/8/1/2", "4/2/2/1/3"],
        "Stride2In32": ["2/2/1/1/1", "2/2/1/1/1", "2/2/1/1/1"],
        "In64": ["4/2/2/1/1", "2/2/4/1/1", "2/4/1/1/1"],
    },
    "Rtx50": {
        "Stride2In112": ["2/2/3/3/2", "1/2/6/3/2", "2/2/3/3/2"],
        "In224": ["2/2/3/3/2", "2/2/6/3/2", "2/2/3/3/1"],
        "Stride2In32": ["1/2/4/1/1", "1/2/1/1/1", "2/4/1/1/1"],
        "In64": ["2/1/8/1/2", "2/2/1/1/3", "4/2/1/1/1"],
    },
}


def k32_port_convs(path, tuning, extra=""):
    variants = {}
    for layer, configs in k32_convs[tuning].items():
        defines = k32_layers[layer]
        for size, config in zip(port_configs, configs):
            mt, nt, waves, ksplit, batch = config.split("/")
            variants[f"PortConv{path}{layer}{size}"] = (f"{defines} -DMT={mt} -DNT={nt} -DWAVES={waves} -DKSPLIT={ksplit} "
                                                        f"-DBATCH={batch} -DLINALG=2 {extra}").rstrip()
    return variants


# Kernels for the RDNA3 layout of AMD's wave matrices (src/shaders/AmdRdna3.hlsli) take the AMD intrinsics' (linalg 0)
# tile configurations; "Rdna3Emu" ones compute it with wave reads instead, to check them on any GPU
rdna3_defines = {"Rdna3": "-DRDNA3=1", "Rdna3Emu": "-DRDNA3=1 -DEMULATE_RDNA3=1"}


# The AMD intrinsics' kernels whose K loop goes over tap rows (BATCH=3, TAP_ROWS in PortConv.hlsl), whatever their layer's
# BATCH. Picked by AMD's D3D12 compiler's code for an RX 9070 XT (dev/aco/asdc), not timed on Windows: no fewer waves in
# flight than the linear loop, the next row's loads out before a row's multiplies, and a shorter path of one wave in a
# rough model with 100 and 250 cycles per load. Fewer instructions alone say little: a fully unrolled loop has the fewest
# and waits for each load. Not Stride2In32Large, whose registers would leave 12 waves of 16
ags_tap_rows = {"In224Medium", "In224Large", "Stride2In32Small", "Stride2In32Medium", "In64Small", "In64Medium", "In64Large"}


def with_batch(defines, batch):
    return re.sub(r"-DBATCH=\d+", f"-DBATCH={batch}", defines)


def port_convs(path, linalg, extra=""):
    variants = {f"PortConv{path}{layer}{size}": f"{defines} {configs[linalg]} -DLINALG={linalg} {extra}".rstrip()
                for layer, defines in port_layers.items() for size, configs in port_configs.items()}
    variants.update({f"PortConv{path}{layer}{size}": f"{defines} {configs[linalg]} -DKSPLIT=1 -DLINALG={linalg} {extra}".rstrip()
                     for layer, (defines, sizes) in refine_configs.items() for size, configs in sizes.items()})
    if path == "Ags":
        variants.update({f"PortConvAgs{name}": with_batch(variants[f"PortConvAgs{name}"], 3) for name in ags_tap_rows})
    return variants


# The fusion U-Net's 12 convs in XeFG's order: input / output channels, kind, lower requant bound
unet_layers = [(16, 16, "pool", 0), (16, 32, "pool", 0), (32, 64, "pool", 0), (64, 128, "pool", 0), (128, 64, "conv", 0),
               (64, 64, "up", 0), (64, 32, "conv", -128), (32, 32, "up", 0), (32, 16, "conv", -128), (16, 16, "up", 0),
               (16, 16, "conv", -128), (16, 16, "up", 0)]
# MT/NT/WAVES/BATCH per layer, measured best on an RX 9070 XT at 1080p, 1440p, 4K output (dev/port/unet_sweep_*.txt);
# F: the up layer's input computed in the conv instead of PortUNetUp.hlsl's pass
unet_configs = {
    "AgsRdna3": [
        "2/1/2/1 2/2/4/1 2/1/2/3 2/1/2/3 1/1/2/3 2/2/2/2 2/1/2/3 4/1/2/3 1/1/2/2 2/1/8/3 2/1/2/3 4/1/8/3",
        "2/1/2/1 2/2/2/3 2/1/2/2 2/1/4/3 1/1/2/3 2/2/2/3 2/1/2/2 4/2/4/2 4/1/2/2 4/1/4/3 2/1/2/3 4/1/4/3",
        "2/1/2/1 2/2/4/1 2/2/2/2 2/1/4/3 2/1/2/3 4/4/2/2 4/2/2/2 4/2/4/1 2/1/8/3 4/1/2/3 4/1/4/3 F12/1/2/3",
    ],
    "LinAlg": [
        "2/1/2/3 2/1/2/3 2/2/2/1 2/1/2/3 1/1/2/3 2/2/2/2 2/1/2/3 1/2/4/3 1/1/2/1 2/1/2/3 2/1/2/3 1/1/2/3",
        "2/1/2/3 2/1/2/3 2/2/2/2 2/1/2/2 1/1/8/3 2/2/2/3 1/2/2/3 2/1/2/3 2/1/2/3 2/1/2/3 2/1/2/1 1/1/2/1",
        "2/1/2/3 2/1/8/1 2/2/2/2 2/1/8/3 1/2/2/2 2/2/2/2 1/2/8/2 2/2/2/2 2/1/8/3 2/1/4/3 2/1/2/3 1/1/2/3",
    ],
    # The same tiles. BATCH is for PortUNetConv.hlsl's BY_BLOCK loop, picked as ags_tap_rows is, not timed on Windows: 3, or
    # 1 where 3's registers leave fewer waves in flight (4 pixel tiles or 2 pooled ones x 2, with several channel blocks).
    # The layers of one block (1, 9, 10) keep the unrolled loop, where many multiplies still wait for their loads
    "Ags": [
        "2/1/2/1 2/2/4/3 2/1/2/3 2/1/2/3 1/1/2/3 2/2/2/3 2/1/2/3 4/1/2/1 1/1/2/3 2/1/8/3 2/1/2/3 4/1/8/3",
        "2/1/2/1 2/2/2/3 2/1/2/3 2/1/4/3 1/1/2/3 2/2/2/3 2/1/2/3 4/2/4/1 4/1/2/1 4/1/4/3 2/1/2/3 4/1/4/3",
        "2/1/2/1 2/2/4/3 2/2/2/1 2/1/4/3 2/1/2/3 4/4/2/1 4/2/2/1 4/2/4/1 2/1/8/3 4/1/2/3 4/1/4/3 F12/1/2/3",
    ],
}


# The Vulkan cooperative matrix kernels' configurations per layer at 1080p, 1440p, 4K: MT/NT/WAVES/KSPLIT[/BATCH, the
# layer's if absent], u the K loop marked for unrolling (UNROLL_K). For RDNA4's layout measured best on an RX 9070 XT
# (dev/vk/coop64/results.txt, kept where they didn't lose in the frame), BATCH 3 (TAP_ROWS in PortConv.comp) where it
# isn't slower: the kernels without it lose 1 to 3% with it, which takes more registers. RDNA3's (unmeasured, AMD's
# Vulkan compiler prefers other tiles than its D3D12 one) keep the ones dev/vk/sweep.py picked on that card before
coop_convs = {
    "": {
        "Stride2In112": ["1/2/2/1", "1/2/8/1u", "4/2/1/1u"],
        "In224": ["2/1/1/1/3u", "1/2/8/1/3u", "4/2/1/1/3"],
        "Stride2In32": ["1/2/2/1/3", "1/4/2/1", "1/4/2/1"],
        "In64": ["2/2/2/1", "2/2/2/1", "1/4/2/1/3"],
    },
    "Rdna3": {
        "Stride2In112": ["1/2/6/3", "1/2/6/3", "2/2/4/1"],
        "In224": ["1/2/6/3", "1/2/6/3", "2/2/2/1"],
        "Stride2In32": ["1/2/2/1", "1/4/2/1", "1/4/2/1"],
        "In64": ["2/2/2/1", "2/2/2/1", "1/4/2/1"],
    },
}


def coop_conv_defines(layer, config):
    """A layer's defines and MT/NT/WAVES/KSPLIT[/BATCH][u] -> the kernel's"""
    mt, nt, waves, ksplit, *batch = config.rstrip("u").split("/")
    return (f"{with_batch(layer, *batch) if batch else layer} -DMT={mt} -DNT={nt} -DWAVES={waves} -DKSPLIT={ksplit}"
            + (" -DUNROLL_K=1" if config.endswith("u") else ""))


# The 3x3 convs on int8 dot products (PortConvDot.comp) per layer, subgroup size (32, 64) and 1080p, 1440p, 4K,
# measured best on an RX 9070 XT (dev/vk/dot_final.txt): OC / PX / WAVES / KSPLIT
dot_layers = {"In224": (224, 224, 1), "Stride2In112": (112, 224, 2), "In64": (64, 64, 1), "Stride2In32": (32, 64, 2)}
dot_convs = {
    "In224": (["8/1/9/9", "8/1/9/9", "8/1/6/3"], ["8/1/9/9", "8/1/9/9", "8/1/6/3"]),
    "Stride2In112": (["8/1/9/9", "8/1/9/9", "16/1/9/9"], ["8/1/9/9", "16/1/6/3", "16/1/6/3"]),
    "In64": (["16/1/6/3", "16/1/3/3", "16/1/2/1"], ["16/1/3/3", "16/1/3/3", "16/1/2/1"]),
    "Stride2In32": (["8/1/2/1", "8/1/2/1", "8/1/2/1"], ["8/1/1/1", "16/1/2/1", "16/1/2/1"]),
}
# The U-Net's convs on int8 dot products (PortUNetConvDot.comp) per subgroup size (32, 64) and 1080p, 1440p, 4K,
# measured best on an RX 9070 XT (dev/vk/unet_dot_final.txt): oN OC, pN PX (1 if absent), wN WAVES, BN BSPLIT,
# ON OSPLIT, tN TW, P PATCH, F the up layer's input computed in the conv (UP; else PortUNetUp.comp's pass first);
# KSPLIT and UNROLL 1
unet_dot_configs = {
    32: ["o16w4P o16w4O2P o16w2P o8w4O2P o8p2w8B8P o8p2w4O2P o8p2w8B2O4P o8p4w4P o8p4w2P Fo16w4t16P o16p4w4P Fo16p2w4t16P",
         "o16w4P o8w2P o16w4O2P o8w4O2P o8w8B8 o8p2w2P o8w2P o8p2w2P o8w4P Fo16w4t16P o16p2w2 o16p4w2P",
         "o16w2P o16w4P o16w2P o8w4P o16p2w8B8P o16p4w4P o8p4w2P o16p4w4P o16p4w4P o16p4w4P o16p2w2P Fo16p4w4t16P"],
    64: ["o16w2P o8w4O2P o16w4O2P o8w4P o8p2w8B8P o8p2w8B2O4P o8w4O2P Fo16w4O2t16P o8p2w2P Fo16p2w4t32 o16p2w4 Fo16p2w4t16",
         "o16w2P o8w4O2P o8w4P o8w4O2P o8p2w8B8P o16w4O2P o8w4O2P Fo16w4O2t16P o16w4P Fo16p2w4t16 o16p2w2P Fo16p2w4t32",
         "o16w4P o16w2P o16w4O2P o16w4O2P o8p4w8B2O4P o16p4w4O2P o16p4w4O2P Fo32w4t16P o16p2w2P Fo16p2w4t16 o16p2w4P "
         "Fo16p2w4t32"],
}
# The DXIL kernels' (PortUNetConvDot.hlsl) picks where they differ, measured through vkd3d-proton on an RX 9070 XT
# (dev/d3d12dot/unet_d3d12.py time): (subgroup size, size class, layer): config. 4K's layer 4 on wave32 takes 16.7 us
# instead of the SPIR-V pick's 19.2
unet_dot_dxil_configs = {(32, 2, 4): "o8p4w8B2O4P"}
# The cooperative matrix kernels', for RDNA4's layout and RDNA3's as coop_convs: r the pool layers' 2x2 max in registers
# (POOL_REGS, RDNA4's layout only), u the K loop marked for unrolling (no faster in the frame on any U-Net layer)
unet_configs["Coop"] = [
    "2/1/2/3r 2/2/1/1r 2/4/8/1r 2/2/4/2r 1/2/1/3 2/2/2/1 2/1/2/3 1/2/2/3 1/1/4/2 2/1/8/3 2/1/4/3 8/1/8/3",
    "2/1/2/1r 2/2/4/1r 2/4/2/1r 2/2/2/2 1/2/4/3 2/2/2/1 1/2/2/3 4/2/4/1 4/1/2/1 4/1/2/1 4/1/8/3 8/1/2/3",
    "2/1/1/3r 2/2/8/1r 2/4/4/3r 2/2/8/2 1/2/2/3 1/4/2/1 2/2/2/1 2/2/4/1 2/1/4/1 4/1/8/3 4/1/8/3 4/1/2/3",
]
# LinAlg's 16x32x8 kernels', measured best on an RTX 3080 Ti and (Rtx50) an RTX 5090 D (dev/la_sweep)
unet_configs["LinAlgK32"] = [
    "2/1/1/2 2/2/1/3 2/2/1/1 2/4/1/1 2/1/4/3 F2/2/2/1 2/2/1/3 F4/2/2/1 4/1/1/1 F4/1/2/3 2/1/1/3 F4/1/2/3",
    "2/1/1/3 2/2/1/2 2/4/1/1 2/4/1/1 2/2/4/3 F4/2/2/1 2/2/1/2 F4/2/2/1 4/1/4/1 F4/1/2/3 4/1/1/3 F4/1/2/3",
    "2/1/1/2 2/2/1/3 2/4/1/1 2/4/2/1 4/2/1/3 4/2/1/1 4/2/1/1 F2/2/2/1 4/1/4/1 F4/1/2/3 4/1/2/2 F8/1/2/3",
]
unet_configs["LinAlgK32Rtx50"] = [
    "2/1/1/2 2/1/1/2 2/2/4/1 2/2/4/1 1/1/1/3 F2/2/2/3 2/1/4/2 F2/2/2/1 1/1/1/1 F4/1/2/3 2/1/1/3 F4/1/2/3",
    "2/1/1/2 2/2/1/2 2/4/1/1 2/2/1/3 2/1/4/3 F2/1/2/3 1/2/1/1 F2/2/2/3 2/1/1/1 F4/1/2/3 2/1/1/3 F4/1/2/3",
    "2/1/1/2 2/2/1/3 2/4/2/1 2/4/2/1 2/2/4/3 F4/2/2/1 2/2/1/1 F2/2/2/1 2/1/1/1 F4/1/2/3 4/1/1/2 F4/1/2/3",
]
# The kernels that make those matrices of 16x16x16 ones need group memory of their own: fewer rows where it runs out
for tuning in ("", "Rtx50"):
    unet_configs[f"LinAlgK32Emu{tuning}"] = [row.replace("F4/2/2/1", "F2/2/2/1")
                                             for row in unet_configs[f"LinAlgK32{tuning}"]]
unet_configs["CoopRdna3"] = [
    "2/1/2/3 2/1/2/3 2/2/2/3 2/2/2/2 2/2/2/3 2/2/2/2 2/1/2/2 1/2/2/3 1/1/4/2 2/1/8/3 2/1/4/3 F8/1/4/1",
    "2/1/2/3 2/1/8/3 2/2/2/3 2/2/2/2 1/2/4/3 2/2/2/2 1/2/2/2 2/2/2/3 4/1/2/1 F8/1/2/1 2/1/2/1 F12/1/2/1",
    "2/1/2/3 2/1/4/3 2/2/2/3 2/2/8/2 2/2/2/3 1/4/2/2 2/2/2/2 F4/2/4/1 2/1/4/1 F8/1/4/1 2/1/4/3 4/1/2/3",
]


def unet_convs(path, linalg, extra="", configs_of=None):
    """The U-Net's kernels (one per distinct define set) and the table NetworkPort.cpp picks them from"""
    variants, rows = {}, []
    for configs in unet_configs[configs_of or path]:
        row = []
        for i, config in enumerate(configs.split()):
            fused = config.startswith("F")
            mt, nt, waves, batch = map(int, config.lstrip("F").rstrip("ru").split("/"))
            cin, cout, kind, lo = unet_layers[i]
            defines = (f"-DCIN={cin} -DCOUT={cout} -DPOOL={int(kind == 'pool')} -DIN_TEX={int(i == 0)} "
                       f"-DOUT_TEX={int(i == 11)} -DUP={int(fused)} -DSKIP_TEX={int(fused and i == 11)} -DLO={lo} "
                       f"-DLINALG={linalg} -DMT={mt} -DNT={nt} -DWAVES={waves} -DKSPLIT=1 -DBATCH={batch}{extra}")
            defines += " -DPOOL_REGS=1" * ("r" in config) + " -DUNROLL_K=1" * ("u" in config)
            name = next((n for n, d in variants.items() if d == defines), f"PortUNet{path}{len(variants)}")
            variants[name] = defines
            row.append(f"{{ {name}, sizeof({name}), {mt}, {nt}, {waves}, {str(fused).lower()} }}")
        rows.append("	{ " + ", ".join(row) + " },")
    extra = ["#ifndef PORT_UNET_VARIANT", "#define PORT_UNET_VARIANT", "#include <cstddef>",
             "// A U-Net conv kernel and the defines its dispatch depends on",
             "struct PortUNetVariant { const uint8_t* blob; size_t size; uint32_t MT, NT, WAVES; bool fused; };",
             "#endif", "", "// [1080p, 1440p, 4K][layer]", f"inline constexpr PortUNetVariant PortUNet{path}Layers[3][12] = {{"]
    return variants, extra + rows + ["};", ""]


# header: (hlsl, target, dxc, {name: defines}[, lines after them])
headers = {
    "WaveMatrixSelfTest.h": ("WaveMatrixSelfTest.hlsl", "cs_6_6", "dxc", {"WaveMatrixSelfTest": "", "WaveMatrixSelfTestRdna3": "-DRDNA3=1"}),
    "PortCoarse.h": ("PortCoarse.hlsl", "cs_6_6", "dxc", {
        "PortCoarseIn": "-DKIND=0", "PortCoarseHead": "-DKIND=3", "PortRepack6468": "-DKIND=10",
        "PortRepackConv": "-DKIND=11", "PortRepackParams": "-DKIND=12", "PortRepackHead": "-DKIND=13",
        "PortRepackHeadBias": "-DKIND=14", "PortRepack16432": "-DKIND=15", "PortRepackUNet": "-DKIND=16",
        "PortRepackUNetParams": "-DKIND=17", "PortRepackConvK32": "-DKIND=18", "PortRepackUNetK32": "-DKIND=19",
    }),
    "PortRefine.h": ("PortRefine.hlsl", "cs_6_6", "dxc", {
        "PortRefineInAgs": "-DKIND=1 -DLINALG=0", "PortRefineHead": "-DKIND=3",
    }),
    "PortRefineLinAlg.h": ("PortRefine.hlsl", "cs_6_10", sm610, {
        "PortRefineInLinAlg": "-DKIND=1 -DLINALG=1", "PortRefineInLinAlgK32": "-DKIND=1 -DLINALG=2",
    }),
    "WaveMatrixSelfTestLinAlg.h": ("WaveMatrixSelfTestLinAlg.hlsl", "cs_6_10", sm610, {
        "LinAlgSelfTest": "-DLINALG=1", "LinAlgSelfTestK32": "-DLINALG=2",
    }),
    "PortRefineDot.h": ("PortRefine.hlsl", "cs_6_6", "dxc", {"PortRefineInDot": "-DKIND=0"}),
    "PortCudaHalf.h": ("PortCudaCopy.hlsl", "cs_6_0", "dxc", {"PortCudaHalfIn": "-DKIND=0 -DHALF_RES=1", "PortCudaHalfOut": "-DKIND=1 -DHALF_RES=1"}),
    "PortCudaCopy.h": ("PortCudaCopy.hlsl", "cs_6_0", "dxc", {"PortCudaIn": "-DKIND=0", "PortCudaOut": "-DKIND=1"}),
    "PortConvAgs.h": ("PortConv.hlsl", "cs_6_6", "dxc", port_convs("Ags", 0)),
    "PortConvLinAlg.h": ("PortConv.hlsl", "cs_6_10", sm610, port_convs("LinAlg", 1)),
    "PortUNetUp.h": ("PortUNetUp.hlsl", "cs_6_6", "dxc", {
        "PortUNetUp": "-DSKIP_TEX=0 -DQUAD=0", "PortUNetUpTex": "-DSKIP_TEX=1 -DQUAD=0",
        "PortUNetUpQuad": "-DSKIP_TEX=0 -DQUAD=1", "PortUNetUpTexQuad": "-DSKIP_TEX=1 -DQUAD=1",
    }),
    "XeFGFlowUp.h": ("XeFGFlowUp.hlsl", "cs_6_6", "dxc", {"XeFGFlowUp": ""}),
    "XeFGStem.h": ("XeFGStem.hlsl", "cs_6_4", "dxc", {
        "XeFGStem": "-DLOW=0", "XeFGStemTen": "-DLOW=0 -DTEN=1", "XeFGStemLow": "-DLOW=1",
        "XeFGStemLowInverted": "-DLOW=1 -DINVERTED=1", "XeFGStemLowTen": "-DLOW=1 -DTEN=1",
        "XeFGStemLowTenInverted": "-DLOW=1 -DTEN=1 -DINVERTED=1",
    }),
    "SharpBlend.h": ("SharpBlend.hlsl", "cs_6_4", "dxc", {
        "SharpBlend": "-DHALF=0", "SharpBlendHalf": "-DHALF=1 -enable-16bit-types",
    }),
    "HalfInputs.h": ("HalfInputs.hlsl", "cs_6_0", "dxc", {"HalfInputs": "", "HalfInputsGrouped": "-DGROUPED=1"}),
    "Distort.h": ("Distort.hlsl", "cs_6_0", "dxc", {"Distort": "", "DistortUint": "-DUINT=1"}),
    "HdrConvert.h": ("HdrConvert.hlsl", "cs_6_0", "dxc", {"HdrConvert": ""}),
    "XeFGSplatPadded.h": ("XeFGSplatPadded.hlsl", "cs_6_0", "dxc", {"XeFGSplatPadded": ""}),
    "XeFGSplatPaddedInverted.h": ("XeFGSplatPadded.hlsl", "cs_6_0", "dxc", {"XeFGSplatPaddedInverted": "-DINVERTED=1"}),
    # Models 17 and 15
    "XeFGSplatPaddedCm.h": ("XeFGSplatPadded.hlsl", "cs_6_0", "dxc", {
        "XeFGSplatPadded17": "-DROWS=16 -DCONSTANTS=b5 -DSPLAT=u8",
        "XeFGSplatPadded17Inverted": "-DROWS=16 -DCONSTANTS=b5 -DSPLAT=u8 -DINVERTED=1",
        "XeFGSplatPadded15": "-DROWS=16", "XeFGSplatPadded15Inverted": "-DROWS=16 -DINVERTED=1",
    }),
    "XeFGFlowScale.h": ("XeFGFlowScale.hlsl", "cs_6_0", "dxc", {"XeFGFlowScale": ""}),
    "PortUNetAgs.h": ("PortUNetConv.hlsl", "cs_6_6", "dxc", *unet_convs("Ags", 0)),
    "PortUNetLinAlg.h": ("PortUNetConv.hlsl", "cs_6_10", sm610, *unet_convs("LinAlg", 1)),
}
# The LinAlg kernels for 16x32x8 matrices (PortLinAlg.hlsli); "K32Emu" ones make those of 16x16x16 matrices, to check
# them on a GPU that only has these
for shape, defines in {"K32": "", "K32Emu": " -DLINALG_K32_ON_16=1"}.items():
    for tuning in ("", "Rtx50"):
        path = f"LinAlg{shape}{tuning}"
        headers[f"PortConv{path}.h"] = ("PortConv.hlsl", "cs_6_10", sm610, k32_port_convs(path, tuning, defines.strip()))
        headers[f"PortUNet{path}.h"] = ("PortUNetConv.hlsl", "cs_6_10", sm610, *unet_convs(path, 2, defines, path))
headers["PortLinAlgK32Emu.h"] = ("PortRefine.hlsl", "cs_6_10", sm610,
                                 {"PortRefineInLinAlgK32Emu": "-DKIND=1 -DLINALG=2 -DLINALG_K32_ON_16=1"})
headers["WaveMatrixSelfTestLinAlgK32Emu.h"] = ("WaveMatrixSelfTestLinAlg.hlsl", "cs_6_10", sm610,
                                               {"LinAlgSelfTestK32Emu": "-DLINALG=2 -DLINALG_K32_ON_16=1"})
for layout, defines in rdna3_defines.items():
    headers.update({
        f"PortConv{layout}.h": ("PortConv.hlsl", "cs_6_6", "dxc", port_convs(layout, 0, defines)),
        f"PortRefine{layout}.h": ("PortRefine.hlsl", "cs_6_6", "dxc", {f"PortRefineIn{layout}": f"-DKIND=1 -DLINALG=0 {defines}"}),
        f"PortUNet{layout}.h": ("PortUNetConv.hlsl", "cs_6_6", "dxc", *unet_convs(layout, 0, " " + defines, "AgsRdna3")),
    })



plain_array = re.compile(r"(alignas\(4\) )?inline constexpr uint8_t (\w+)\[\] = \{\n(.*?)\n\};", re.S)


def hex_bytes(text):
    return bytes(int(b, 16) for b in re.findall(r"0x([0-9A-F]{2})", text))


def hex_lines(data):
    return ["\t" + ", ".join(f"0x{b:02X}" for b in data[i:i + 24]) + "," for i in range(0, len(data), 24)]


def read_blobs(header):
    """The blobs of a written header by array name, in its order"""
    text = open(os.path.join(here, header)).read()
    return {name: hex_bytes(body) for _, name, body in plain_array.findall(text)}


def write_header(header, lines):
    open(os.path.join(here, header), "w", newline="\n").write("\n".join(lines))
    print("wrote", os.path.join(here, header))


def array(name, data, comment=None, aligned=False):
    lines = [f"// {comment}"] if comment else []
    lines.append(f"{'alignas(4) ' if aligned else ''}inline constexpr uint8_t {name}[] = {{")
    return lines + hex_lines(data) + ["};", ""]


# The cooperative matrix kernels for AMD's other layout (RDNA3, see PortMatrix.glsl) take the first one's tile
# configurations; "Rdna3Emu" ones get that layout's elements by shuffles, to check them on a GPU with the first
coop_layouts = {"": "", "Rdna3": "-DRDNA3=1", "Rdna3Emu": "-DRDNA3=1 -DEMULATE_RDNA3=1"}


def unet_rs(d):
    """The root signature of a U-Net conv kernel for Vulkan with defines d (strings)"""
    rs = "RootConstants(num32BitConstants=12, b0), UAV(u1), SRV(t1), SRV(t2), SRV(t3), UAV(u0)"
    if d["IN_TEX"] == "1" or d["SKIP_TEX"] == "1":
        rs += ", DescriptorTable(SRV(t4))"
    elif d["UP"] == "1":
        rs += ", UAV(u2)"
    if d["OUT_TEX"] == "1":
        rs += ", DescriptorTable(UAV(u3))"
    return rs


def coop_header(layout=""):
    """PortCoop<layout>.h: the port's cooperative matrix kernels for D3D12OnVk as SPIR-V, each with the serialized root
    signature its bindings are written against (binding N is root parameter N). Tile configurations: the AMD
    intrinsics', whose register layout the cooperative matrices of the same GPUs have. A layout's header only has the
    kernels that read an accumulator's elements, and takes the root signatures from PortCoop.h"""
    path, extra = f"Coop{layout}", coop_layouts[layout]
    convs, unet_of = (coop_convs[""], "Coop") if not layout else (coop_convs["Rdna3"], "CoopRdna3")
    conv_rs = "RootConstants(num32BitConstants=12, b0), UAV(u1), SRV(t1), SRV(t2), UAV(u0)"
    layers = {**port_layers, **{layer: defines for layer, (defines, _) in refine_configs.items()}}
    kernels = {f"PortConv{path}{layer}{size}": ("PortConv.comp",
                                                 f"{coop_conv_defines(layers[layer], config)} {extra}".rstrip(), conv_rs)
               for layer, configs in convs.items() for size, config in zip(port_configs, configs)}
    kernels[f"PortRefineIn{path}"] = ("PortRefineIn.comp", extra, "RootConstants(num32BitConstants=16, b0), "
                                      "DescriptorTable(SRV(t0)), DescriptorTable(SRV(t1)), SRV(t2), SRV(t3), UAV(u0)")
    unet, table = unet_convs(path, 0, configs_of=unet_of)
    for name, defines in unet.items():
        rs = unet_rs(dict(x[2:].split("=") for x in defines.split()))
        defines = " ".join(x for x in defines.split() if "LINALG" not in x and "KSPLIT" not in x)
        kernels[name] = ("PortUNetConv.comp", f"{defines} {extra}".rstrip(), rs)
    # The same for every layout
    up_rs = "RootConstants(num32BitConstants=12, b0), UAV(u1), UAV(u2), UAV(u0)"
    shared = {"PortUNetUpCoop": ("PortUNetUp.comp", "-DSKIP_TEX=0", up_rs),
              "PortUNetUpTexCoop": ("PortUNetUp.comp", "-DSKIP_TEX=1", up_rs + ", DescriptorTable(SRV(t2))"),
              "PortUNetUpQuadCoop": ("PortUNetUp.comp", "-DSKIP_TEX=0 -DQUAD=1", up_rs),
              "PortUNetUpTexQuadCoop": ("PortUNetUp.comp", "-DSKIP_TEX=1 -DQUAD=1", up_rs + ", DescriptorTable(SRV(t2))"),
              "PortMatrixSelfTest": ("PortMatrixSelfTest.comp", "", "UAV(u0)")}
    # PortCoop.h has every U-Net layer's root signature, its up input fused or not: the other layouts' kernels and the
    # dot product kernels (PortDot.h) take theirs from there, whichever tiles PortCoop.h's own kernels have
    unet_all = [unet_rs({"IN_TEX": str(int(i == 0)), "UP": str(int(up)), "SKIP_TEX": str(int(up and i == 11)),
                         "OUT_TEX": str(int(i == 11))})
                for i, (_, _, kind, _) in enumerate(unet_layers) for up in ((0, 1) if kind == "up" else (0,))]
    if not layout:
        signatures = {rs: f"PortCoopRootSignature{i}" for i, rs in
                      enumerate(dict.fromkeys([k[2] for k in {**kernels, **shared}.values()] + unet_all))}
    else:
        coop = open(os.path.join(here, "PortCoop.h")).read()
        signatures = {rs: re.search(rf"// {re.escape(rs)}\ninline constexpr uint8_t (\w+)\[\]", coop).group(1)
                      for rs in dict.fromkeys(k[2] for k in kernels.values())}
    if not layout:
        kernels.update(shared)

    out = ["// Generated by build.py from PortConv.comp, PortRefineIn.comp, PortUNetConv.comp, PortUNetUp.comp and",
           "// PortMatrixSelfTest.comp, don't edit", "#pragma once", "#include <cstddef>", "#include <cstdint>", ""]
    if layout:
        out[1:2] = ["// PortUNetConv.comp for the layout PortMatrix.glsl calls RDNA3, don't edit"]
        out[5:5] = ['#include "PortCoop.h"']
    # Kernels with the same code are one array: the ones whose defines only differ in what their code doesn't use, and
    # a layout's that don't read their own elements, which PortCoop.h has
    seen = {}
    if layout:
        for known, data in read_blobs("PortCoop.h").items():
            seen.setdefault(data, known)
    with tempfile.TemporaryDirectory() as tmp:
        for rs, signature in signatures.items() if not layout else ():
            src, blob = os.path.join(tmp, "rs.hlsl"), os.path.join(tmp, "rs.bin")
            open(src, "w").write(f'#define RS "{rs}"\n')
            subprocess.run(["dxc", "-nologo", "-T", "rootsig_1_1", "-E", "RS", "-Fo", blob, src], check=True)
            out += array(signature, open(blob, "rb").read(), rs)
        for name, (comp, defines, rs) in kernels.items():
            spv = os.path.join(tmp, "cs.spv")
            subprocess.run(["glslang", "-V", "--quiet", "--target-env", "vulkan1.3", "-g0", "-I" + here] + defines.split()
                           + ["-o", spv, os.path.join(here, comp)], check=True)
            # A quarter of the size: the kernels repeat their statements per matrix
            subprocess.run(["spirv-opt", "-O", spv, "-o", spv], check=True)
            data = open(spv, "rb").read()
            if data in seen:
                out += [f"// {comp} {defines}".rstrip(), f"inline constexpr auto& {name} = {seen[data]};", ""]
            else:
                seen[data] = name
                out += array(name, data, f"{comp} {defines}".rstrip(), True)
    out += ["// A kernel's root signature"]
    if not layout:
        out += ["struct PortCoopKernel { const uint8_t* blob; const uint8_t* rootSignature; size_t size; };"]
    out += [f"inline constexpr PortCoopKernel Port{path}Kernels[] = {{"]
    out += [f"\t{{ {name}, {signatures[rs]}, sizeof({signatures[rs]}) }}," for name, (_, _, rs) in kernels.items()]
    out += ["};", "", "// A 3x3 conv kernel and the defines its dispatch depends on"]
    if not layout:
        out += ["struct PortCoopConv { const uint8_t* blob; size_t size; uint32_t MT, NT, WAVES, KSPLIT; };", ""]
    out += ["// [In224, Stride2In112, In64, Stride2In32][1080p, 1440p, 4K]", f"inline constexpr PortCoopConv Port{path}Convs[4][3] = {{"]
    for layer in ("In224", "Stride2In112", "In64", "Stride2In32"):
        row = []
        for size, config in zip(port_configs, convs[layer]):
            d = dict(x[2:].split("=") for x in coop_conv_defines(layers[layer], config).split())
            name = f"PortConv{path}{layer}{size}"
            row.append(f"{{ {name}, sizeof({name}), {d['MT']}, {d['NT']}, {d['WAVES']}, {d['KSPLIT']} }}")
        out.append("\t{ " + ", ".join(row) + " },")
    out += ["};", ""] + table
    write_header(f"PortCoop{layout}.h", out)


def unet_dot_pick(i, config, lanes):
    """U-Net layer i's config of unet_dot_configs -> its kernel's defines and the rest of its PortUNetDotVariant"""
    c = {k: int(v) for k, v in re.findall(r"([opwBOt])(\d+)", config)}
    fused, patch = config.startswith("F"), "P" in config
    oc, px, waves, bsplit, osplit = (c.get(k, 1) for k in "opwBO")
    tw = c.get("t", 0)
    cin, cout, kind, lo = unet_layers[i]
    d = {"CIN": cin, "COUT": cout, "POOL": int(kind == "pool"), "IN_TEX": int(i == 0), "OUT_TEX": int(i == 11),
         "UP": int(fused), "SKIP_TEX": int(fused and i == 11), "LO": lo, "LANES": lanes, "OC": oc, "PX": px,
         "WAVES": waves, "BSPLIT": bsplit, "OSPLIT": osplit, "PATCH": int(patch), "TW": tw}
    return d, f"{oc}, {px}, {lanes}, {waves}, {osplit}, {bsplit}, {tw}, {str(patch).lower()}, {str(fused).lower()}"


def dot_header():
    """PortDot.h: the port's 3x3 convs and U-Net convs on int8 dot products for D3D12OnVk as SPIR-V, written against
    the cooperative matrix kernels' root signatures (PortCoop.h's), and the tables NetworkPort.cpp dispatches them by:
    per kernel the defines its group count depends on, LANES being the subgroup size its pipeline needs"""
    coop = open(os.path.join(here, "PortCoop.h")).read()
    signature = lambda rs: re.search(rf"// {re.escape(rs)}\ninline constexpr uint8_t (\w+)\[\]", coop).group(1)
    out = ["// Generated by build.py from PortConvDot.comp and PortUNetConvDot.comp, don't edit", "#pragma once",
           "#include <cstddef>", "#include <cstdint>", '#include "PortCoop.h"', ""]
    seen, compiled, kernels = {}, {}, []

    def kernel(comp, defines, lanes, name, rs, optimize=True):
        """The kernel's array name. Kernels with the same code and subgroup size are one array: the subgroup size of a
        pipeline is the one of its array's table entries"""
        nonlocal out
        if (comp, defines) in compiled:
            return compiled[comp, defines]
        spv = os.path.join(tmp, "cs.spv")
        subprocess.run(["glslang", "-V", "--quiet", "--target-env", "vulkan1.3", "-g0", "-I" + here] + defines.split()
                       + ["-o", spv, os.path.join(here, comp)], check=True)
        if optimize:
            subprocess.run(["spirv-opt", "-O", spv, "-o", spv], check=True)
        data = (lanes, open(spv, "rb").read())
        if data in seen:
            out += [f"// {comp} {defines}", f"inline constexpr auto& {name} = {seen[data]};", ""]
        else:
            seen[data] = name
            kernels.append((name, signature(rs)))
            out += array(name, data[1], f"{comp} {defines}", True)
        compiled[comp, defines] = name
        return name

    convs, unet = [], []
    with tempfile.TemporaryDirectory() as tmp:
        for lanes, wave in ((32, 0), (64, 1)):
            rows = []
            for layer, (cin, cout, stride) in dot_layers.items():
                row = []
                for size, config in zip(port_configs, dot_convs[layer][wave]):
                    oc, px, waves, ksplit = map(int, config.split("/"))
                    defines = (f"-DCIN={cin} -DCOUT={cout} -DSTRIDE={stride} -DLANES={lanes} -DOC={oc} -DPX={px} "
                               f"-DWAVES={waves} -DKSPLIT={ksplit}")
                    name = kernel("PortConvDot.comp", defines, lanes, f"PortConvDot{lanes}{layer}{size}",
                                  "RootConstants(num32BitConstants=12, b0), UAV(u1), SRV(t1), SRV(t2), UAV(u0)")
                    row.append(f"{{ {name}, sizeof({name}), {oc}, {px}, {lanes}, {waves}, {ksplit} }}")
                rows.append("\t\t{ " + ", ".join(row) + " },")
            convs += ["\t{"] + rows + ["\t},"]

            rows = []
            for configs in unet_dot_configs[lanes]:
                row = []
                for i, config in enumerate(configs.split()):
                    d, entry = unet_dot_pick(i, config, lanes)
                    defines = " ".join(f"-D{k}={v}" for k, v in d.items())
                    # Without spirv-opt: it runs out of memory (over 8 GB) on the PATCH variants, and the driver
                    # unrolls the loops itself, so the others' code is no better with it
                    unet_names = [n for (comp, _), n in compiled.items() if comp == "PortUNetConvDot.comp"]
                    name = kernel("PortUNetConvDot.comp", defines, lanes, f"PortUNetDot{lanes}_{len(unet_names)}",
                                  unet_rs({k: str(v) for k, v in d.items()}), optimize=False)
                    row.append(f"{{ {name}, sizeof({name}), {entry} }}")
                rows.append("\t\t{ " + ", ".join(row) + " },")
            unet += ["\t{"] + rows + ["\t},"]
    out += ["// A kernel's root signature", "inline constexpr PortCoopKernel PortDotKernels[] = {"]
    out += [f"\t{{ {name}, {rs}, sizeof({rs}) }}," for name, rs in kernels]
    out += ["};", "", "// A 3x3 conv kernel on dot products and the defines its dispatch depends on, LANES its subgroup size",
            "struct PortDotConv { const uint8_t* blob; size_t size; uint32_t OC, PX, LANES, WAVES, KSPLIT; };", "",
            "// [subgroups of 32, of 64][In224, Stride2In112, In64, Stride2In32][1080p, 1440p, 4K]",
            "inline constexpr PortDotConv PortDotConvs[2][4][3] = {"] + convs + ["};", ""]
    out += ["// A U-Net conv kernel on dot products and the defines its dispatch depends on (PortUNetConvDot.comp), LANES",
            "// its subgroup size; fused: the up layer's input computed in the conv",
            "struct PortUNetDotVariant { const uint8_t* blob; size_t size; uint32_t OC, PX, LANES, WAVES, OSPLIT, BSPLIT, TW; "
            "bool patch, fused; };", "",
            "// [subgroups of 32, of 64][1080p, 1440p, 4K][layer]",
            "inline constexpr PortUNetDotVariant PortUNetDotLayers[2][3][12] = {"] + unet + ["};", ""]
    write_header("PortDot.h", out)


def dxil(dxc, target, hlsl, defines):
    """hlsl compiled with defines, the DXIL container's bytes"""
    with tempfile.TemporaryDirectory() as tmp:
        blob = os.path.join(tmp, "cs.dxil")
        subprocess.run([dxc, "-nologo", "-T", target, "-E", "main", "-O3", "-HV", "2021", "-Qstrip_debug",
                        "-Qstrip_reflect"] + defines.split() + ["-Fo", blob, os.path.join(here, hlsl)], check=True)
        return open(blob, "rb").read()


def dot_dxil_header():
    """PortDotDxil.h: PortDot.h's kernels as DXIL for D3D12 (PortConvDot.hlsl and PortUNetConvDot.hlsl, Shader Model 6.6
    with the wave size and root signature in the blob) and their tables, in PortDot.h's structs. The same picks but
    unet_dot_dxil_configs'. Kernels with the same code are one array. dxc takes up to a minute for one, so they're
    compiled 8 at a time"""
    jobs = {}  # (hlsl, defines): array name, in the order of the tables
    convs, unet = [], []
    for lanes, wave in ((32, 0), (64, 1)):
        rows = []
        for layer, (cin, cout, stride) in dot_layers.items():
            row = []
            for size, config in zip(port_configs, dot_convs[layer][wave]):
                oc, px, waves, ksplit = map(int, config.split("/"))
                defines = (f"-DCIN={cin} -DCOUT={cout} -DSTRIDE={stride} -DLANES={lanes} -DOC={oc} -DPX={px} "
                           f"-DWAVES={waves} -DKSPLIT={ksplit}")
                name = jobs.setdefault(("PortConvDot.hlsl", defines), f"PortConvDotDxil{lanes}{layer}{size}")
                row.append(f"{{ {name}, sizeof({name}), {oc}, {px}, {lanes}, {waves}, {ksplit} }}")
            rows.append("\t\t{ " + ", ".join(row) + " },")
        convs += ["\t{"] + rows + ["\t},"]

        rows = []
        for size, configs in enumerate(unet_dot_configs[lanes]):
            row = []
            for i, config in enumerate(configs.split()):
                d, entry = unet_dot_pick(i, unet_dot_dxil_configs.get((lanes, size, i), config), lanes)
                defines = " ".join(f"-D{k}={v}" for k, v in d.items())
                count = sum(hlsl == "PortUNetConvDot.hlsl" for hlsl, _ in jobs)
                name = jobs.setdefault(("PortUNetConvDot.hlsl", defines), f"PortUNetDotDxil{lanes}_{count}")
                row.append(f"{{ {name}, sizeof({name}), {entry} }}")
            rows.append("\t\t{ " + ", ".join(row) + " },")
        unet += ["\t{"] + rows + ["\t},"]

    with ThreadPoolExecutor(8) as pool:
        blobs = list(pool.map(lambda job: dxil("dxc", "cs_6_6", *job), jobs))

    out = ["// Generated by build.py from PortConvDot.hlsl and PortUNetConvDot.hlsl, don't edit", "#pragma once",
           "#include <cstdint>", '#include "PortDot.h"', ""]
    seen = {}
    for ((hlsl, defines), name), data in zip(jobs.items(), blobs):
        out.append(f"// {hlsl} {defines}")
        if data in seen:
            out += [f"inline constexpr auto& {name} = {seen[data]};", ""]
            continue
        seen[data] = name
        out += array(name, data)
    out += ["// [subgroups of 32, of 64][In224, Stride2In112, In64, Stride2In32][1080p, 1440p, 4K]",
            "inline constexpr PortDotConv PortDotDxilConvs[2][4][3] = {"] + convs + ["};", ""]
    out += ["// [subgroups of 32, of 64][1080p, 1440p, 4K][layer]",
            "inline constexpr PortUNetDotVariant PortUNetDotDxilLayers[2][3][12] = {"] + unet + ["};", ""]
    write_header("PortDotDxil.h", out)


if sys.argv[1:2] == ["--extract"]:
    os.makedirs(sys.argv[3], exist_ok=True)
    for name, data in read_blobs(sys.argv[2]).items():
        open(os.path.join(sys.argv[3], name + ".bin"), "wb").write(data)
    sys.exit()

only = sys.argv[1:]
for layout in coop_layouts:
    if not only or f"PortCoop{layout}.h" in only:
        coop_header(layout)
# PortDot.h names PortCoop.h's root signatures, whose numbers follow PortCoop.h's kernels
if not only or "PortDot.h" in only or "PortCoop.h" in only:
    dot_header()
if not only or "PortDotDxil.h" in only:
    dot_dxil_header()
for header, (hlsl, target, dxc, variants, *extra) in headers.items():
    if only and header not in only:
        continue
    if not dxc:
        sys.exit(f"{header} needs DXC 1.10.2611 or newer, set DXC_SM610 to its dxc.exe")
    out = [f"// Generated by build.py from {hlsl}, don't edit", "#pragma once", "#include <cstdint>", ""]
    for name, defines in variants.items():
        data = dxil(dxc, target, hlsl, defines)
        out.append(f"// {defines}")
        out += array(name, data)
    out += extra[0] if extra else []
    write_header(header, out)
