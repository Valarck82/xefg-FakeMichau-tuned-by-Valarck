# Overclockers' network kernels

The `.comp` files, `layout.glsl` and `network-root.note` here come unchanged, but for `tail_compose.comp`, from **Overclockers'
[XeFG-Native-ACO](https://github.com/Overclockers/XeFG-Native-ACO)** (v14-preview, commit 27b8489,
`experiments/native-aco`), which is under the GPLv3 (`LICENSE`). Its own notice says that it's derived from
[FakeMichau's dlssg-to-xefg at 7b98268](https://github.com/FakeMichau/dlssg-to-xefg/commit/7b98268dae7fd9adc9c972df01e9de7024a929e2),
whose tensors and weight layouts these kernels read and write.

They run XeFG's three networks on RDNA 3 and 4 with DirectX 12 (`../Overclockers.h`, which follows the dispatches, the arguments
and the choice of kernels in their `src/NativeAco.h` and `src/NetworkPort.cpp`). `../OverclockersObjects.h` has them compiled
from these files by `experiments/aco-win-rdna2/overclockers_objects.py`, whose entry code, PAL metadata and changes for RDNA 3's
matrix layout follow their `pal.py`, `build.py` and `rdna3/build.py`. None of their compiled objects are used.

`tail_compose.comp` is their `tail_compose_map.comp`: the fusion U-Net's last layer and the composition of the generated frame in
one. It's changed to find this port's descriptors and numbers, and to go by this port's motion map
(`../../shaders/tuned/TunedMotionMap.glsl`) instead of theirs.
