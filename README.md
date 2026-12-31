# dlssg-to-xefg by FakeMichau (tuned by valarck)

A fork of FakeMichau's [dlssg-to-xefg](https://github.com/FakeMichau/dlssg-to-xefg), from its
build 26 with selected changes from builds 27 through 37, with more speed-ups and a cleaner UI in the generated frames. The original
does the hard part: all credit for it goes to its author. Please don't report problems with this version there.

## [⬇ Download the latest build](../../releases/latest)

[All the builds](../../releases) · [What changed in each one](CHANGELOG.md)

## What this fork adds

The quality and performance tweaks are always on, as in FakeMichau's own builds: the menu has no switch for them. **Advanced** has
**Cleaner UI** and **Sharper motion**, which can be turned off, and the **Lossy options**, which are off.

| Option | What it does |
|---|---|
| **Rewritten warp** and **Optical warp in composition** | XeFG's warp, its heaviest pass after the U-Net, with about half the math and without storing its images. A few pixels change by 1/1023, on hard edges by up to 4/1023 |
| **Faster networks** | Parts of XeFG's networks rewritten for RDNA 2. Same image |
| **Skip unneeded waits** | Passes that don't depend on each other run at the same time. Same image. Vulkan only |
| **Direct output**, **Optimize MFG copies** | Fewer copies of the generated frames. Same image |
| **Cleaner UI** | Removes the faint copies that the crosshair, map and texts leave beside them while the camera moves, and keeps the UI sharper. It goes by the game's HUD-less image or OptiScaler's HUDFix, and finds the UI on its own where there's neither |
| **Faster splat** | Half the writes when the motion vectors are moved to the generated frame, with edges of moving things a little less defined. On DX12 and Vulkan, grayed out in games whose depth isn't inverted or whose motion vectors are of the output's size. Under **Lossy options** |
| **Reuse** of the flow nets and the U-Net, **U-Net resolution** | More speed for some image quality. Under **Lossy options** |


## The original

Lets games with DLSS Frame Generation use Intel's XeSS Frame Generation (XeFG) instead, so you get frame generation
on AMD, Intel and older Nvidia cards. Inspired by Nukem9's [dlssg-to-fsr3](https://github.com/Nukem9/dlssg-to-fsr3).

## What you get

- Up to 6x frame generation. XeFG normally stops at 4x, and at 2x on non-Intel cards.
- Works in DirectX 12 and Vulkan games.
- Compatible models share flow networks across generated frames at 3x and above.
- RDNA3 and RDNA4 get the biggest boost thanks to reimplementing some shaders on INT8 matrices (WMMA or LinAlg on DX12,
  cooperative matrices on Vulkan) and optimizing the kernels to take advantage of that. LinAlg can be considered WIP.
- RDNA2 runs those kernels on INT8 dot products instead, on DX12 and on Vulkan, there with RADV and with AMD's Windows
  driver, the latter by FakeMichau.
- Nvidia RTX cards run them as CUDA kernels on their tensor cores, on DX12 and Vulkan with any driver, vkd3d-proton
  included. LinAlg takes over on DX12 where the CUDA kernels can't run.
- vkd3d-proton doesn't expose INT8 WMMA, so on RADV XeFG runs on vkd3d-proton's Vulkan device through its
  interop instead. On RDNA3 and RDNA4 that needs ``VK_EXT_cooperative_matrix_maintenance1``, RDNA2 runs the dot
  products there too, or on vkd3d-proton's D3D12 with the switch below off.
- Its own tab in the OptiScaler menu with a few settings.

## Installing

You need OptiScaler v10, for now only out as a [nightly build](https://github.com/optiscaler/OptiScaler-nightly/releases).
The 0.9 releases can't load this mod.

1. Download the zip from this fork's [latest release](../../releases/latest).
2. Go to where `OptiScaler.ini` is, open the `OptiScaler` **subfolder** there and extract the zip inside it. If there's no such
   subfolder, extract it next to `OptiScaler.ini`. It adds `custom\dlssg-to-xefg-vlck`.
   The original has another folder, so you can have both installed.
3. That folder also needs `libxess_fg.dll` from XeFG 1.3.1 or 1.3.4, unless the game already comes with
   one. To use yours instead of the game's, put it next to this plugin's dll, in `custom\dlssg-to-xefg-vlck\dlssg`.
4. Start the game, open the OptiScaler menu and set up frame generation in one of these two ways:

   **The game has DLSS Frame Generation**

   - **FG Input**: `DLSSG via Nvngx`
   - **FG Nvngx**: `dlssg-to-xefg-vlck`
   - Turn on DLSS Frame Generation in the game's settings.

   **The game doesn't have it, or you want another input**

   - **FG Input**: any other one, for example `OptiFG (Upscaler)` or `FSR 3.1 FG`
   - **FG Output**: `DLSSG`
   - **FG Nvngx Replacement**: `dlssg-to-xefg-vlck`
   - This way also needs the Streamline dlls in OptiScaler's `streamline` folder.

5. Click **Save Settings** and restart the game.

After that you'll find a **dlssg-to-xefg (Valarck)** tab under Plugins in the OptiScaler menu.

With both installed, the **FG Nvngx** list has `dlssg-to-xefg`, the original, and `dlssg-to-xefg-vlck`, this fork. Each one has
its own settings and log. After changing from one to the other, click **Save Settings** and restart the game, so that only the
one in use is loaded.

### Updating from v11.7 or older

Those versions used the original's folder, `custom\dlssg-to-xefg`. A new one doesn't replace them: until you change it, OptiScaler
keeps loading the old one. With the game closed:

1. If you put `libxess_fg.dll` or `igxess_fg.dll` in `custom\dlssg-to-xefg\dlssg`, move them to
   `custom\dlssg-to-xefg-vlck\dlssg`.
2. Delete `custom\dlssg-to-xefg`. If you want the original too, extract its zip after that.
3. In `OptiScaler.ini`, set `FGNvngxReplacement=dlssg-to-xefg-vlck`, or pick it in the menu later as in step 4 above.
4. To keep your settings, rename `[Plugin.dlssg-to-xefg]` to `[Plugin.dlssg-to-xefg-vlck]` in the same file. Otherwise the new defaults apply.

## Settings

The tab shows whether XeFG is running and how much GPU time it takes. Settings are saved in `OptiScaler.ini`.

- **Model** appears on Intel GPUs and on other GPUs when model `16` is available. It defaults to Auto.
  Changing it recreates XeFG. Unavailable models are grayed out.
  - `18`: the default network, for every GPU, and the one that this fork's speed-ups are for.
  - `17`: the same network on XMX, or on Intel's own kernels on Intel GPUs without it. Intel and DX12 only.
  - `15`: made for several fake frames per real one. Intel and DX12 only.
  - `16`: the same as `15` for any GPU, on DX12 and Vulkan. It has none of the speed-ups, so expect it to be slower. You have
    to provide `igxess_fg.dll` from Intel's driver 101.8531 or 101.8626 yourself, no other version has it: take it from the
    `Graphics` folder of the extracted driver installer and put it next to this dll. Without it `18` runs.
  - Auto takes `17` on Intel GPUs that can run it and `18` on all others. Only Intel GPUs without XMX that can't run `17` take
    `16` at 3x and up, if the file is there.
- **Variant** (Auto): which kernels run model `18`, the image is the same with all of them. It isn't saved: every start of the game is
  in Auto.
  - `Stock`: XeFG's own shaders.
  - `DP4a (AMD)`: INT8 dot products, Auto's pick on RDNA2, and in Vulkan games on RDNA3 and RDNA4 with RADV where the matrices can't run.
  - `WMMA (AMD)`, or `Coop matrix` on Vulkan: INT8 matrices, Auto's pick on RDNA3 and RDNA4.
    **Advanced → Lossy options → U-Net resolution → 1/2** and the half-size side frames work here too.
  - `Cuda (Nvidia)`: the tensor cores of RTX cards, Auto's pick there.
    **Advanced → Lossy options → U-Net resolution → 1/2** halves both network dimensions.
    At 3× and above you can instead halve only the side frames. Moving edges may soften.
  - `LinAlg (SM 6.10)`: INT8 matrices on DX12 with the 1.621 Agility SDK, Auto's pick where none of the above run.
- **ACO** is available on supported RDNA 2 GPUs with native Windows DX12. The name appears beside the active variant when the dedicated kernels run.
  It needs DP4a. **Advanced → ACO** toggles the dedicated kernels during play and saves your choice.
  It is on by default. If you had turned it off in the menu, it stays off.
  While it's on, the plugin compares it with the regular shaders and turns it off if they differ.
  That can cause some stutter for the first seconds after it turns on, about 30, also at the start of a session.
  It can accelerate six coarse flow and six refinement passes, and the fusion U-Net. The plugin times them against
  the usual ones and keeps the faster. Linux doesn't need it: RADV already compiles with ACO.
  On RDNA 3 (RX 7000, and the 740M to 780M) and RDNA 4 (RX 9000) it is new and off by default: turn it on in **Advanced → ACO**. It runs the
  networks on the kernels of [Overclockers/XeFG-Native-ACO](https://github.com/Overclockers/XeFG-Native-ACO) (GPLv3), compiled from their
  source. That project is derived from FakeMichau's dlssg-to-xefg. RDNA 3.5 doesn't have it. With the U-Net at a lower resolution
  (**Lossy options**), its first and last layers stay on the regular kernels.
  With Cleaner UI off, that last layer and the composition can also run in one kernel of theirs, and at 3x and above it writes straight into
  the game's output. With Cleaner UI on, both run as usual.
  To compare with the v20 dedicated kernels, set `DLSSG_TO_XEFG_ACO_V20=1` before launching the game and keep ACO on.
- **Always on**, each where it's supported: Direct output, optimized MFG copies, both warp optimizations, faster networks, fewer waits, and
  motion vectors and depth at a lower resolution. Flow networks are shared at 3x and above on compatible models.
  On model 18, objects leaving the screen between real frames may show artifacts. To compare without all of these, Cleaner UI and Sharper
  motion, set `DLSSG_TO_XEFG_TWEAKS=0` before launching the game. `DLSSG_TO_XEFG_HALF_INPUTS=0` only keeps the game's resolution of motion
  vectors and depth, if moving edges lose detail.
- **Advanced** reveals **Cleaner UI** and **Sharper motion**, both on by default. Sharper motion restores texture detail in motion and may
  cost extra GPU time. Opening or closing Advanced leaves all settings unchanged.
- On NVIDIA in DX12, Advanced also has **Keep driver optimization on**, off by default. It keeps the driver optimizing shaders while frame
  generation runs, the game's too. It can lower frame generation's GPU time on some RTX cards, and it may lower the game's frame rate. If you
  used the switch in the menu before, your choice stays.
- On Intel GPUs the two warp optimizations and Cleaner UI start off. Turning on Cleaner UI turns on all three.
- **Lossy options** enables a separate preset for reuse, U-Net scaling and Faster splat. Uncheck it to stop
  these effects while retaining the preset. **Maximum savings** sets the strongest preset. **Restore defaults**
  clears the preset and switches the group off. Neither button changes the other settings.
  Use OptiScaler's **Save Settings** to keep changes across restarts.
- **Show**, next to Cleaner UI, colors what it found in the fake frames. Only in Vulkan games where FakeMichau's Cleaner UI runs,
  it's his too, and it isn't saved. Green is held, yellow is marked but left to XeFG, purple is a see-through panel, blue is scene
  that a copy of the UI is kept out of.
- **Debug** contains debug lines and per-dispatch logging. Leave profiling off for normal play.
- When upgrading, **Quality tweaks** and **Performance tweaks** that were saved as off are on again. Saved reuse, splat and U-Net resolution
  settings still apply.
- **UI interpolation** (on): turn it off if UI glitching is distracting to you. Only available in games that give a
  HUD-less image.
- **Cleaner UI** runs on model 18 with UI interpolation on, where the warp shaders are available.
  **Status** says in a few words what it goes by. Hover over that line for information about the UI source.
  - `Using HUDless from ...`: by the image without UI that the game gives. It gives the best result.
  - `Using HUDfix`: by the one that OptiScaler's **HUDFix** takes when **FG Input** is `OptiFG (Upscaler)`. If the menu says that
    it has the UI in it, try a lower **Limit** next to HUDFix, or a higher one if it lacks a part of the scene. If it says
    that it looks wrong, try another one. If it says that it's another frame's, as happens in Pragmata, turn off OptiScaler's
    **Use Game's Reflex Markers**.
  - `Checking ..., move the camera`: it can only tell whether the image is good once something moves.
  - `using UI detection`: there's no such image, or it isn't usable, so it finds the UI on its own and makes that image itself. It cleans less.
    Check the log for details about the HUD-less image and any ReShade add-ons.
  - `nothing to clean`, `nothing is cleaned`: the game gives the image through nvngx, so Cleaner UI goes by nothing else. It has no UI over it
    now, or isn't usable for the moment.
  - `with its colors adapted to the frame's`: a mod changes the colors after the game gives that image, and it has learnt the change.
- **Run on vkd3d-proton's Vulkan device** (on): Linux only, shows up where XeFG can run there. Leave it on.
  In games on vkd3d-proton, **Status** says which of the two XeFG is running on: its Vulkan device or its D3D12.

## Something's wrong?

Check `dlssg_to_xefg_intel_is_better.log` next to the dll, and include it if you open an issue. The session before is in `dlssg_to_xefg_intel_is_better.previous.log`: send that one if the game froze or crashed and you have started it again since.

## Without OptiScaler

The dll works as a drop-in for `nvngx_dlssg.dll` with any loader that calls it directly. Put `libxess_fg.dll` next to
it.

## Building

Visual Studio 2026 (v145 toolset) and CMake on PATH. Clone with `--recursive` (or run
`git submodule update --init --recursive`), open `dlssg-to-xefg.sln` and build Release x64. The output lands in
`bin\Release`.

This fork's code is in the `Tuned*` files of `src` and in `src/shaders/tuned`, which has the shaders, the headers made
from them (committed, so building the dll doesn't need a shader compiler) and the `build_*.py` scripts that make them.
See [the offline ACO build instructions](experiments/aco-win-rdna2/README.md) to reproduce the native objects for RDNA 2, 3 and 4.

## License

GPLv3, see [LICENSE](LICENSE), as the original. Modified from FakeMichau's build 26, with selected changes from builds 27 through 37, by Valarck in
December 2026.
