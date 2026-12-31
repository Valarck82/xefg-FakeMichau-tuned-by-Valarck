# Rebuilding the RDNA 2 flow kernels for native DX12

The release builds from the checked-in headers. These optional tools reproduce the PAL compute objects on Linux.
Use a CPU-only build environment without a GPU device node, with Mesa revision 78fd465 built in its
`build` subdirectory, RADV, Vulkan headers, libdrm, SPIRV-Tools, Python with msgpack, GCC and LLVM with AMDGPU support.

From this directory, run the following commands.

```bash
python3 build_offline.py /path/to/mesa ../../obj/aco
bash check.sh
python3 pack.py
python3 direct_targets.py
python3 flow_objects.py
python3 full_waits.py
g++ -std=c++20 check_flow.cpp -o ../../obj/aco/check_flow
../../obj/aco/check_flow ../../obj/aco/flow
```

The compiler device selects each architecture and compiles the same SPIR-V. No shader is dispatched.
The direct_targets.py step verifies that all seven targets produce the same ACO instructions and register configuration.
It checks the Navi 22 object against DirectBlob.h and emits DirectTargets.h for the other six.
The flow generator compiles the dedicated refinement shader and three coarse variants. It checks their
dispatch axes and packages only identical instruction streams with per-target metadata. The last check
reconstructs all 35 objects and compares them byte for byte against the compiler output.
These checks do not predict game performance or driver compatibility.
full_waits.py then changes two things in all 35, which check_flow no longer compares: the wait before the barrier, and MEM_ORDERED.
Its header says why.

## The fusion U-Net

`src/aco/UNetObjects.h` has the U-Net's kernels, 26 of them for the three size classes, from the SPIR-V that the port runs
on Vulkan (`src/aco/UNet.h` says which). They are built with Mesa 25.2.8 on RADV's null device, which needs no GPU:

```bash
python3 patch_mesa.py /path/to/mesa-25.2.8   # its header has the build's commands
python3 unet_objects.py /path/to/mesa-25.2.8
g++ -O2 -std=c++20 check_unet.cpp -o ../../obj/aco/check_unet
../../obj/aco/check_unet
```

unet_objects.py requires the same instructions and registers for all seven targets, and no scratch memory or spills.
check_unet.cpp runs every object from its first instruction on an emulator of the instructions it uses, bound to its
argument table as in the plugin, and compares every output byte with the layer in plain C++. It also covers the guards
for groups and tables that aren't the object's. What it can't check is the import by AMD's driver, the waits between
instructions and the speed. In the game the plugin times DXIL, all the objects, and only those of layers 3 to 8, and
stays on DXIL unless another is faster. It starts 5 seconds after the check below, holds times only against those of the same generated frame of a
pair, and measures again when they contradict each other or ACO is turned on in the menu. A failed import turns the U-Net's objects off.

`check_flow_bytes KIND CHIP` runs the five flow kernels on the same emulator against `PortConvDot.comp`'s arithmetic.

## Before the game uses any of it

A driver may load an object and still run it with other registers. Then the kernels end without writing, and their time alone
would make them the fastest. So `src/aco/Check.h` compares outputs in the game first, 512 KB at a time, on the CPU when the GPU is done.

- A flow net's six layers all run once more on the machine code after the frame has all it needs, with the same objects, tensors and
  barriers as in use. The last tensor, which a later evaluation may read, gets back what it had. Every byte of every layer three times.
- One of the U-Net's layers runs once more on the machine code, into a buffer of its own. Every byte of every layer once.

When that is done the network's measuring starts. The flow nets have to be the same byte for byte. In the U-Net 1 of 256 may be 1 apart, for the
rounding of its floats. Two wrong pieces in a row turn ACO off on the device, and the log says which layer, how
much of it wasn't written and the driver's version.

A fault that only comes now and then can get past that. So while ACO is in use a regular kernel makes one random layer again, every
48 recordings of a network and after 64 right pieces at a size every 256, and a random piece is compared with what was shown.
Two networks' are at least 16 recordings apart, so that no frames in a row take longer. A wrong one is followed by the same layer at once, and the second wrong one ever turns ACO off. What is shown until then is wrong: this limits a fault, it doesn't
prevent it. `check_check.cpp` has the cases that need no GPU.

Its first result came from an RX 6600: the coarse net's layer 2 was right and layer 3 wasn't written at all. A layer's object has its
table's address in the code, and `Binary::Bind` marked that in the first word of the object's internal hash only. The second word is
the one for pipeline caches (LLVM's AMDGPUUsage, AMDPAL metadata), and all layers of a kernel had the same: a driver that goes by it
takes layer 2's object for all six. Now all four words of the hashes differ for every table, which `check_flow.cpp` checks. That this was the
cause fits all that was seen, but only a run on the GPU can show it.

At XeFG's resolution layers 0 and 11 stay on DXIL, since they use XeFG's textures. At 3/4 and 1/2 all twelve have one.

## RDNA 3 and RDNA 4

`src/aco/MatrixObjects.h` has the networks' cooperative matrix kernels, FakeMichau's, which the port runs on Vulkan: the same tensors, weights
and constants as the `WMMA (AMD)` ones on DX12. `src/aco/Matrix.h` says which kernel each layer takes, and which GPUs have them.

```bash
python3 patch_mesa.py /path/to/mesa-25.2.8
python3 matrix_objects.py /path/to/mesa-25.2.8 ../../obj/aco/matrix
g++ -O2 -std=c++23 check_matrix.cpp -o ../../obj/aco/check_matrix
../../obj/aco/check_matrix
```

A kernel has one object for all the chips of a generation whose code is the same, or two. The registers a group starts with on GFX11 and
GFX12 and the metadata of their objects follow Overclockers/XeFG-Native-ACO v14-preview. `check_matrix.cpp` runs every object, on all six
machines, on the emulator of `check_unet.cpp` and compares every output byte. It doesn't see waits, hazards, the driver's import or the speed.
The coarse net at 4K on RDNA 4 takes the 1440p kernel, since its own needs more registers than there are.

### Overclockers' kernels

`src/aco/overclockers` has the kernels of [Overclockers/XeFG-Native-ACO](https://github.com/Overclockers/XeFG-Native-ACO) (GPLv3, derived from
FakeMichau's dlssg-to-xefg), compiled here from their source into `src/aco/OverclockersObjects.h`. `src/aco/Overclockers.h` has the
arguments and dispatches of each. **The port doesn't use them yet.** On the emulator they write the same bytes as the regular kernels.

```bash
python3 -I overclockers_objects.py /path/to/mesa-25.2.8 ../../obj/aco/overclockers
g++ -O2 -std=c++23 check_overclockers.cpp -o ../../obj/aco/check_overclockers
../../obj/aco/check_overclockers 78
```

In the game the same comparisons and the same timing as on RDNA 2 decide whether they are used.

The PAL argument layout and network root signature come from
[Overclockers/XeFG-Native-ACO](https://github.com/Overclockers/XeFG-Native-ACO) under GPLv3.
The AMD extension headers come from the
[FidelityFX SDK](https://github.com/Uklosk/FidelityFX-SDK-2.0.0/tree/a525cb7982282746aef9f03285d8e0099eaca738/Kits/FidelityFX/api/internal/dx12/AmdExtD3D).
