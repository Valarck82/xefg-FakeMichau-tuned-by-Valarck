# Handoff: test build 130 (vlck v25 test 2)

Work in progress on branch `claude/project-thread-otrjpo`. Not on `main`, not published. This file is updated with each step; delete it
before the branch is merged.

## Goal

One test build with everything below. VALLARk doesn't want a partial one: **don't compile until the ACO part is finished**.

## Done

- 3X and up on DX12: every generated frame goes through the dll's own textures and is copied (`src/FrameGenerator.cpp`, commit 91301f0).
  Meant for the Wuthering Waves glitch on an RX 9070, where a frozen image alternated with the game. No tester has confirmed it.
- NVIDIA: warp root signature with constant network weights (5d8afae).
- **Keep driver optimization on** is off by default (`src/Plugin.h`, `src/Plugin.cpp`, README). The key is only written when the switch is
  used, so a choice made by hand stays.
- Menu line "ACO: not faster on this GPU, using the regular shaders" (`acoDxSlower` in `src/Plugin.h`, `src/Plugin.cpp`,
  `src/NetworkPort.cpp`).
- Overclockers' ACO kernels compiled from their source, not from their binaries: `src/aco/overclockers/` (GLSL, licence, credits),
  `src/aco/OverclockersObjects.h` (the objects), `src/aco/Overclockers.h` (arguments and dispatch of each pass).
  `experiments/aco-win-rdna2/overclockers_objects.py` makes them, `check_overclockers.cpp` compares them with the regular kernels on an
  emulator: every byte is the same on gfx1201 (RX 9070) and gfx1100. The other four chips: see the last section.

These edits since 91301f0 haven't been compiled with MSVC yet.

## Missing

**Nothing calls `src/aco/Overclockers.h` yet.** RDNA 3 and 4 still run the older kernels of `src/aco/MatrixObjects.h`, which testers measured
slower than DXIL on two RX 9070. What's left:

1. A D3D12 part (for example `src/aco/OverclockersDirect.h`):
   - Root signature 1.1, flags 0. Parameter 0: 48 root constants at b0. Parameters 1 to 4: descriptor tables of one range each: SRV t0,
     SRV t1, SRV t2, UAV u0. Serialize with `D3D12SerializeVersionedRootSignature` from d3d12.dll.
   - One pipeline per `Overclockers::Kernel`, from `Find` + `Load`, imported as `Aco22::Pipeline::Create` does in `src/aco/Direct22.h` (it
     needs an optional root signature parameter), with `Overclockers::Threads` threads. They are static: no address patching, no argument
     table in upload memory, which is probably part of why the older ones are slow.
   - To run a `Pass`: root signature, pipeline, `used` constants from `words`, the tables its builder's comment names, dispatch x, y, z,
     and **one** UAV barrier.
2. `src/NetworkPort.cpp`, wherever `matrices` / `AcoMatrices` is used (`PrepareFlow`, the coarse net, the refinement net, the U-Net):
   replace those kernels with `CoarseIn`, `FlowConv`, `CoarseHead`, `RefineIn`, `RefineFused` or `RefineHead`, `UNetLayer`, `UNetTail`.
   The tensors and weights are the same as the DXIL kernels', so layers can be mixed. Make few pipelines per recording (`port.acoBudget`);
   DXIL runs until a net's set is complete, and a failure puts that net back on DXIL.
3. Lossy options:
   - U-Net at 1/2 or 3/4, and side frames at reduced size: layers 0 and 11 stay on the regular kernels (they read tensors there, not XeFG's
     textures), 1 to 10 can run on theirs.
   - Reuse of the refinement net: call `RefineFused` with `keep`, so that layer 7's output is there for the next frame; on a reused frame run
     layers 0 and 1 and `RefineHead`. Reuse of the coarse net runs only its head. Deep reuse of the U-Net only skips layers.
4. Keep the check in the game (`RecordAcoCheck`, `CollectAcoCheck`) for layers whose output is a tensor: run the pass once more with
   `Buffer(2, ...)` on the check's target. Heads and tail write XeFG's own resources and can only be compared in the emulator.
5. Remove `src/aco/MatrixObjects.h` and the unused parts of `src/aco/Matrix.h`, `matrix_objects.py` and `check_matrix.cpp`. Keep `Target`,
   `Matrices` and `Select`.
6. CHANGELOG entry and the README's ACO paragraph, with the credits.

## Rules

- **Cleaner UI must work with ACO on**: keep this port's composition and warp. Don't take the image passes of Overclockers.
- **Lossy options must work with ACO on.** Where one doesn't fit a kernel, use the regular kernel there and say which.
- On RDNA 3 and 4 ACO stays **off by default**, is compared with the regular kernels in the game, and falls back to them if it differs or
  isn't faster. RDNA 2, NVIDIA, Intel and Vulkan don't change.
- **Keep driver optimization on** stays off by default.
- Credits in README, CHANGELOG and notes: Overclockers with a link to <https://github.com/Overclockers/XeFG-Native-ACO> (GPLv3), and
  **FakeMichau by name** for every change that comes from him. Keep the licence notices in the files.
- Image faults: don't bring back what already damaged another game's image. Go through the written list of fixed faults and its captures
  with the final code, after the last change and before compiling. The list isn't in this repository: ask VALLARk for
  `daños-ya-arreglados.md`. Nothing since v25 touches the Cleaner UI shaders except the NVIDIA warp's root signature.
- Don't say that the glitch or ACO's speed is fixed until testers confirm it.

## Compiling the test build without publishing it

`.github/workflows/test-artifact.yml` compiles on a push to this branch that touches `src/**`. Put `[skip ci]` in the message of every
commit that isn't the final one. The final push, without it, makes one build: a zip as the run's artifact and a draft release. **Leave the
draft as a draft.** Don't push to `testing` or `valarck`: those are for published versions. The build's name and number are in
`src/TunedVersion.h`.

## Not checked

- None of Overclockers' kernels has run on a real GPU from this port.
- gfx1101, gfx1102, gfx1103 and gfx1200 on the emulator: not finished when this was written.
