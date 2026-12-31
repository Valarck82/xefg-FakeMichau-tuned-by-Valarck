# Handoff: test build 130 (vlck v25 test)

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

## Results of build 130 (commit ac12f0b)

The build compiled and is a draft release, not published. First log, from a tester's RX 9070 at 1440p and 3X with ACO on, no errors:

| Network | Regular | ACO | Chosen |
| --- | --- | --- | --- |
| U-Net | 192 to 197 us | 151 to 155 us | ACO, every time both series were completed |
| Coarse flow | 57 us | 64 us | regular |
| Refinement flow | 62 us | 75 us | regular |

One card and one game so far.

## Missing

- Small: between the first and the second series about 10 s pass in which ACO disappears from the status line, and that looks like a
  failure. The menu should say something like "ACO: measuring" until it's settled (`src/Plugin.cpp`, next to `acoDxSlower`; the state is in
  `AcoTest` and `Aco22::Trial`, `src/NetworkPort.cpp` and `src/aco/Trial.h`).
- The two flow nets are slower on ACO on that RX 9070. Overclockers' own choices that aren't here: the refinement net's tensor layout
  above 1440p, and their image passes.
- A tester's answer about the frozen image at 3X in Wuthering Waves (RX 9070).
- An RTX 5080 with **Keep driver optimization on** off.
- Before v25.1: the captures of the list of fixed image faults, run again with the final code. They weren't run again for build 130.
- Ask VALLARk before compiling again, and before publishing anything.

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

- Overclockers' kernels on RDNA 3 and on Navi 44: only in the emulator, no real GPU yet.
- The heads of the flow nets and the U-Net's last layer write XeFG's own resources: they are compared in the emulator, not in the game.
