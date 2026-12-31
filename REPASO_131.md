# Fixed-damage check for test build 131

Code checked: `a9a5a7c` of `claude/project-thread-otrjpo`, against the published v25 (`70e9ca0`).

It's a simulation that runs Cleaner UI's kernels on captured frames of the games. It is not a game, and not a real GPU of the user's.

**What the build changes here:** Cleaner UI's shaders, `TunedMap.h`, `TunedMatch.inl`, `TunedColors.h` and `TunedOptical.inl` have no changes from `70e9ca0`. `TunedHudDrawn.comp` was compared with the one that the simulation runs, and it's the same code.

**What this check doesn't cover:** the new code of the build. That is the ACO kernels on RDNA 3 and 4, the U-Net's last layer and composition in one kernel, the direct output from 3X on, and the NVIDIA warp with constant weights. None of it runs in the simulation.

"Same" is the same figures as v25's own check of 2026-12-30.

| Rows of the list | Capture | Result |
|---|---|---|
| 8, 20 | Borderlands 4 | Same |
| 9 | Stellar Blade, two outputs | Same, 0 pixels unlike v23.1 |
| 9 | NTE, two outputs | Same, 0 pixels unlike v23.1 |
| 9 | Four short captures of other scenes | Three the same. The fourth had 726 pixels unlike v23.1 in v25's check and 0 now: it varies between runs of the same code |
| 4, 7 | NTE and Stellar Blade with the HUDless image half a frame off | Same |

## Still running

Rows 1, 2, 3, 5, 6, 10 to 19 and 21: STALKER 2, Cyberpunk 2077, the long take of NTE, and the interface put into the image.
