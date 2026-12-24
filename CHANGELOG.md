# Changelog

The first entry is the next release: pushing it here builds the dll and publishes it with these notes.

## v10 (build 77)

Changes since v9 (build 76):

- **The options on an RTX 3080 in STALKER 2**, which v9 didn't fix: another shader was the one that failed. It has been
  changed so that it should load there. The options also did nothing on DX12 below Shader Model 6.6, and now they do.
- **Cleaner UI** also works on the side of the screen that the scene leaves by when the camera turns, cleans thin and small
  crosshairs again, and doesn't start over after a skipped frame. It does less work per frame than in v9.
- **Faster splat** no longer turns itself off when *Sharper motion* or *UI interpolation* changes on DX12, and comes back
  by itself after frames where it can't run.
- With the warps on, the game no longer crashes on DX12 if it has a `libxess_fg.dll` whose warp isn't one the dll knows.
- If a shader can't be created, only what needs it is left out, and the menu says what.
- The log has the options in use, the DirectX version and the step where a shader failed.
- The tab in the OptiScaler menu is now called **dlssg-to-xefg (Valarck)**.

This build hasn't been tested on a real GPU yet. If something goes wrong,
`dlssg_to_xefg_intel_is_better.log`, next to the dll, says what.

## v9 (build 76)

Based on FakeMichau's build 25. Changes since v8 (build 74):

- **A fix for GPUs whose driver couldn't create one of the shaders**, seen on an RTX 3080: NVIDIA and Intel now use the
  version of that shader that did load there. If one still fails, only its option is left out, and the menu and the log say
  which.
- **Cleaner UI** learns the interface from every pair of frames, and no longer leaves copies by the edge of the
  screen.
- **Sharper motion** runs inside the composition with *UI interpolation* off too, so it no longer turns off the warps.
- **Faster splat** no longer turns itself off at start on Vulkan, and the menu says whether it's at work.
- On DX12 the dll gives its video memory back when you switch to another frame generator.
- The tab in the OptiScaler menu has a name of its own, to tell it apart from the original's. The folder and your settings
  stay the same.

This build hasn't been tested on a real GPU yet. If something goes wrong,
`dlssg_to_xefg_intel_is_better.log`, next to the dll, says what.
