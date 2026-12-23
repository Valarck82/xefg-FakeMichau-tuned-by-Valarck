# Changelog

The first entry is the next release: pushing it here builds the dll and publishes it with these notes.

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
