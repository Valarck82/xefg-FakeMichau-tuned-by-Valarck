# Handoff: test build 131 (vlck v25 test)

Build 131 adds Overclockers' final step to build 130: the U-Net's last layer and the composition in one kernel. State:

- [x] `src/aco/overclockers/tail_compose.comp`: their kernel 793 (`tail_compose_map.comp`) with this port's descriptors, numbers and motion
      map. Compiled into `src/aco/OverclockersObjects.h` as `Kernel::TailCompose` (generator: `experiments/aco-win-rdna2/overclockers_objects.py`).
- [x] `Overclockers::UNetCompose` (`src/aco/Overclockers.h`) makes its pass. Emulator (`check_overclockers.cpp`, `Compose`): all six chips
      pass, at most 1 of 1023 away from `TunedCompositionQuads.comp` in floats.
- [x] Its root signature and pipeline (`OverclockersDirect.h`): 48 constants and ten tables, the order is in the kernel's `layout(set = ...)`.
- [x] `RecordUNet` leaves out the last layer (`DeferTail`), XeFG's composition records the kernel (`RecordCompose`). If anything else comes,
      the last layer runs late (`LateTail`). Only with Cleaner UI off, a U-Net at full resolution and its ACO kernels already chosen.
      `MeasureCompose` first compares its image with `NativeQuads`' and then times it against the separate passes, both in private images.
- [x] Direct output at 3X and up, RDNA 3/4 with ACO on (`GameOutput`, `NetworkPort::Wrote`): XeFG still gets only the dll's textures. The
      dll's own composition, in one pass, writes the game's output and says so. Otherwise the copy runs. Not with Cleaner UI by tiles.
- [x] Menu: "ACO: measuring". The profile adds " ACO" to the passes that run on it.
- [x] Build number, CHANGELOG, README, the workflow's notes.
- [x] The captures of the list of image faults, run with a9a5a7c: `REPASO_131.md`. None is worse than v25. They do not cover the new kernel.
- [x] One build: 6fd0858, run 52946827345, compiled on MSVC and in a draft release, not published. Nothing here has run on a real GPU.
- [ ] Testers: an RX 7000 or 9000 with ACO on and Cleaner UI off (image, log), 3X in Wuthering Waves, an RTX 5080 with the driver option off.

Left out: their warp (RDNA 4 only, waves of 64). About 95 of 540 us on an RX 9070.

# Build 130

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
