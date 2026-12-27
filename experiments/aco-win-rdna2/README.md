# Rebuilding the RDNA 2 refinement kernel for native DX12

The release builds from the checked-in headers. These optional tools reproduce the PAL compute objects on Linux.
Use a CPU-only build environment without a GPU device node, with Mesa revision 78fd465 built in its
`build` subdirectory, RADV, Vulkan headers, libdrm, SPIRV-Tools, Python with msgpack, GCC and LLVM with AMDGPU support.

From this directory, run the following commands.

```bash
python3 build_offline.py /path/to/mesa ../../obj/aco
bash check.sh
python3 pack.py
python3 direct_targets.py
```

The compiler device selects each architecture and compiles the same SPIR-V. No shader is dispatched.
The last step verifies that all seven targets produce the same ACO instructions and register configuration.
It checks the Navi 22 object against DirectBlob.h and emits DirectTargets.h for the other six.
These checks do not predict game performance or driver compatibility.

The PAL argument layout and network root signature come from
[Overclockers/XeFG-Native-ACO](https://github.com/Overclockers/XeFG-Native-ACO) under GPLv3.
The AMD extension headers come from the
[FidelityFX SDK](https://github.com/Uklosk/FidelityFX-SDK-2.0.0/tree/a525cb7982282746aef9f03285d8e0099eaca738/Kits/FidelityFX/api/internal/dx12/AmdExtD3D).
