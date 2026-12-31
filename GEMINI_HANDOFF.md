# Handoff: test build 130 (vlck v25 test 2)

Branch `claude/project-thread-otrjpo`. Not on `main`, not published. This file is updated with each step; delete it before the branch is
merged.

## Done

- 3X and up on DX12: every generated frame goes through the dll's own textures and is copied (`src/FrameGenerator.cpp`). Meant for the
  Wuthering Waves glitch on an RX 9070. No tester has confirmed it.
- NVIDIA: warp root signature with constant network weights. **Keep driver optimization on** is off by default; a choice made by hand stays.
- Menu line "ACO: not faster on this GPU, using the regular shaders".
- RDNA 3 and 4 on DX12: ACO runs Overclockers' kernels for the three networks. `src/aco/overclockers/` (their source),
  `src/aco/OverclockersObjects.h` (compiled from it), `src/aco/Overclockers.h` (arguments), `src/aco/OverclockersDirect.h` (root signature
  and pipelines), and `RunPass`, `CheckPass`, `PreparePasses`, `RecordCoarse`, `RecordRefine` and `RecordUNet` in `src/NetworkPort.cpp`.
- Lossy options with it: with the U-Net or the side frames at a lower resolution, layers 0 and 11 stay on the regular kernels. The reuse
  options run on theirs. Cleaner UI's passes are the port's own, not touched.
- Emulator: the same bytes as the regular kernels on gfx1100 to gfx1103, gfx1200 and gfx1201.

## Missing

- The one test build, if `Actions` has no successful run for this branch's last commit: fix what fails and push again.
- Testers' results: RX 9070 with ACO on (speed and check in the log), and 3X in Wuthering Waves.
- If ACO is still slower on an RX 9070, compare with Overclockers' own choices that aren't here: the refinement net's tensor layout above
  1440p, and their image passes.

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
- The heads of the flow nets and the U-Net's last layer write XeFG's own resources: they are compared in the emulator, not in the game.
