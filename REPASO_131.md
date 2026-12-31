# Fixed-damage check for test build 131

Code checked: `a9a5a7c` of `claude/project-thread-otrjpo`, against the published v25 (`70e9ca0`).

It's a simulation that runs Cleaner UI's kernels on captured frames of the games. It is not a game, and not a real GPU of the user's.

**What the build changes here:** Cleaner UI's shaders, `TunedMap.h`, `TunedMatch.inl`, `TunedColors.h` and `TunedOptical.inl` have no changes from `70e9ca0`. `TunedHudDrawn.comp` was compared with the one that the simulation runs, and it's the same code.

**What this check doesn't cover:** the new code of the build. That is the ACO kernels on RDNA 3 and 4, the U-Net's last layer and composition in one kernel, the direct output from 3X on, and the NVIDIA warp with constant weights. None of it runs in the simulation.

"Same" is the same figures as v25's own check of 2026-12-30.

| Rows of the list | Capture | Result |
|---|---|---|
| 8, 20 | Borderlands 4 | Same |
| 9 | Stellar Blade and NTE, six outputs | Same, 0 pixels unlike v23.1 |
| 9 | Four short captures of other scenes | Three the same. The fourth had 726 pixels unlike v23.1 in v25's check and 0 now: it varies between runs of the same code |
| 4 | NTE, interface also in the HUDless image | Same: error 0.041, 0.163 with Cleaner UI off |
| 5, 6 | Stellar Blade, a large sight added | Lines 16, text and box 2, no part missing. In v25's check this step ran out of memory, and its figures from the later run alone weren't kept. v24 BETA 2 had 14 and 2 |
| 7, 17 | Stellar Blade, interface also in the HUDless image | Same: error 13.1 on it and 45.2 next to it |
| 1, 2, 3, 16 | STALKER 2 with the binoculars open, slow and fast turns | Same |
| 1, 10, 15 | STALKER 2, the "^" in its other shapes and colors, 14 variants, and other colors in all four takes | Same |
| 11, 18 | STALKER 2's black rim, 125 and 300 pixels per frame | Same |
| 9 | NTE and Stellar Blade, 59 pairs in a row | Same error in the two NTE outputs (8.632 and 11.461), and the same figures in Stellar Blade |
| 12, 19, 21 | STALKER 2's opening, three takes | Same. Two takes were asked for one output more or another one, so they aren't the same run: where they can be compared, the error on the lines is within 0.2 of 1023 (44.4, 30.5 and 23.0, against 44.3, 30.2 and 22.9) |
| 13 | Cyberpunk 2077, loose pixels around the see-through sight, 18 moments | Same |
| 14 | NTE, the long take: places wrongly taken for marks | Same as v24.1 in each of the 59 pairs: at most 24 of 14400 halfway, 0 at the end |
| new | A cockpit and a gun that stay on the screen (drawn by hand, not from a game), three cases | Same |

## Result

- **All 21 rows were run, and none is worse than in v25.** What differs is in captures that also vary between runs of the same code.
- **Rows 5 and 6** have no valid v25 figures to be set against, only v24 BETA 2's. All the parts of the sight are there.
- **What was already visible in v25 still is:** double lines for a moment when STALKER 2's binoculars open, among others. This check says that nothing got worse, not that those are fixed.
- **Not checked by this:** everything that build 131 adds (see above), its speed, and any real GPU. Those need the review of the code and a test in a game.
