# dlssg-to-xefg by FakeMichau (tuned by valarck)

A fork of FakeMichau's [dlssg-to-xefg](https://github.com/FakeMichau/dlssg-to-xefg), from its
build 26 and with changes from its builds 27, 28 and 29, with more speed-ups and a cleaner UI in the generated frames. The original
does the hard part: all credit for it goes to its author. Please don't report problems with this version there.

## [⬇ Download the latest build](../../releases/latest)

[All the builds](../../releases) · [What changed in each one](CHANGELOG.md)

## What this fork adds

The speed-ups that preserve image quality, the ones that **Apply recommended** sets in the menu, are on unless you have saved
something else. On Intel GPUs, **Rewritten warp** and **Optical warp in composition** start off. Everything else is off, and
**Defaults (original)** turns all of it off. Check **Advanced** to see each option on its own.

| Option | What it does |
|---|---|
| **Rewritten warp** and **Optical warp in composition** | XeFG's warp, its heaviest pass after the U-Net, with about half the math and without storing its images. A few pixels change by 1/1023, on hard edges by up to 4/1023 |
| **Faster networks** | Parts of XeFG's networks rewritten for RDNA 2. Same image |
| **Skip unneeded waits** | Passes that don't depend on each other run at the same time. Same image. Vulkan only |
| **Direct output**, **Optimize MFG copies** | Fewer copies of the generated frames. Same image |
| **Cleaner UI** | Removes the faint copies that the crosshair, map and texts leave beside them while the camera moves, and keeps the UI sharper. It goes by the game's HUD-less image or OptiScaler's HUDFix, and finds the UI on its own where there's neither |
| **Faster splat** | Half the writes when the motion vectors are moved to the generated frame, with edges of moving things a little less defined. Not part of *Apply recommended* |
| **Reuse** of the flow nets and the U-Net, **U-Net resolution**, **Reduced MVs and depth** | More speed for some image quality. Not part of *Apply recommended* |

The menu only shows what your GPU and mode can use. If a driver can't create the shaders of an option, that option is
left out and the menu and the log say so.

It's developed and tested on an RX 6700M (RDNA 2) on Linux. The other GPUs run the same passes, but
have been tested far less, so logs from them are welcome.

## The original

Lets games with DLSS Frame Generation use Intel's XeSS Frame Generation (XeFG) instead, so you get frame generation
on AMD, Intel and older Nvidia cards. Inspired by Nukem9's [dlssg-to-fsr3](https://github.com/Nukem9/dlssg-to-fsr3).

## What you get

- Up to 6x frame generation. XeFG normally stops at 4x, and at 2x on non-Intel cards.
- Works in DirectX 12 and Vulkan games.
- Optional tweaks for all GPUs: shared flow nets, lower res MVs/depth and sharper motion (read about them below).
- RDNA3 and RDNA4 get the biggest boost thanks to reimplementing some shaders on INT8 matrices (WMMA or LinAlg on DX12,
  cooperative matrices on Vulkan) and optimizing the kernels to take advantage of that. LinAlg can be considered WIP.
- RDNA2 runs those kernels on INT8 dot products instead, on DX12 and on Vulkan with RADV. So do other GPUs that have those but
  can't run INT8 matrices, such as NVIDIA's GTX 16 series.
- Nvidia RTX cards run them as CUDA kernels on their tensor cores, on DX12 and Vulkan with any driver, vkd3d-proton
  included. LinAlg takes over on DX12 where the CUDA kernels can't run.
- vkd3d-proton doesn't expose INT8 WMMA, so on RADV XeFG runs on vkd3d-proton's Vulkan device through its
  interop instead. On RDNA3 and RDNA4 that needs ``VK_EXT_cooperative_matrix_maintenance1``, RDNA2 runs the dot
  products there too, or on vkd3d-proton's D3D12 with the switch below off.
- Its own tab in the OptiScaler menu with a few settings.

## Installing

You need [OptiScaler](https://github.com/optiscaler/OptiScaler).

1. Download the zip from this fork's [latest release](../../releases/latest).
2. Extract it into your OptiScaler folder (the one with `OptiScaler.ini`). It adds `custom\dlssg-to-xefg-vlck`.
   The original has another folder, so you can have both installed.
3. The OptiScaler folder also needs `libxess_fg.dll` from XeFG 1.3.1 or 1.3.4, unless the game already comes with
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
4. To keep your settings, rename `[Plugin.dlssg-to-xefg]` to `[Plugin.dlssg-to-xefg-vlck]` in the same file. Otherwise they start
   as **Apply recommended** leaves them.

## Settings

The tab shows whether XeFG is running and how much GPU time it takes. Settings are saved in `OptiScaler.ini`.

- **Model** (Auto): which of XeFG's networks runs. It's there on Intel GPUs, and on any other GPU with the file for `16`.
  Changing it recreates XeFG.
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
  - `DP4a`: INT8 dot products. Auto's pick on RDNA2, and on the GPUs that have them and can run none of the ones below, such as
    NVIDIA's GTX 16 series. On Intel's it's never Auto's pick.
  - `WMMA (AMD)`, or `Coop matrix` on Vulkan: INT8 matrices, Auto's pick on RDNA3 and RDNA4.
  - `Cuda (Nvidia)`: the tensor cores of RTX cards, Auto's pick there.
  - `LinAlg (SM 6.10)`: INT8 matrices on DX12 with the 1.621 Agility SDK, Auto's pick where neither WMMA nor
    Cuda runs, except on RDNA2.
- The original's **Tweaks** switch is three separate options here:
  - **Share flow nets between fake frames** (on): faster at 3x and 4x, but on `18` objects that left the screen between the
    two real frames may show artifacts. Always on at 5x, 6x and in constant fps mode.
  - **Reduced MVs and depth** (off, under *Speed-ups* with **Advanced** checked): half the output resolution where the
    game upscales by less than 2x (up to 1.9x), and 80 % of the game's from 2x on. Faster, but edges of moving things are a little
    less accurate.
  - **Sharper motion** (off): keeps the detail of moving textures that XeFG blurs, most visible on roads in racing games.
    Slightly slower.
- **UI interpolation** (on): turn it off if UI glitching is distracting to you. Only available in games that give a
  HUD-less image.
- **Cleaner UI** (off): only for model `18`, with **UI interpolation** on. It turns on **Rewritten warp** and **Optical warp in
  composition**, which it needs. The menu says below it how it finds the UI:
  - `Using HUDless from ...`: by the image without UI that the game gives. It gives the best result.
  - `Using HUDfix`: by the one that OptiScaler's **HUDFix** takes when **FG Input** is `OptiFG (Upscaler)`. If the menu says that
    it has the UI in it, try a lower **Limit** next to HUDFix, or a higher one if it lacks a part of the scene. If it says
    that it looks wrong, try another one. If it says that it's another frame's, as happens in Pragmata, turn off OptiScaler's
    **Use Game's Reflex Markers**.
  - `Checking ..., move the camera`: it can only tell whether the image is good once something moves.
  - `using UI detection`: there's no such image, or it isn't usable, so it finds the UI on its own and makes that image itself. It cleans less.
    The menu and the log say why the image isn't used, and name the ReShade add-ons that may be the cause.
  - `nothing to clean`, `nothing is cleaned`: the game gives the image through nvngx, so Cleaner UI goes by nothing else. It has no UI over it
    now, or isn't usable for the moment.
  - `with its colors adapted to the frame's`: a mod changes the colors after the game gives that image, and it has learnt the change.
- **Run on vkd3d-proton's Vulkan device** (on): Linux only, shows up where XeFG can run there. Leave it on.

## Something's wrong?

Check `dlssg_to_xefg_intel_is_better.log` next to the dll, and include it if you open an issue.

## Without OptiScaler

The dll works as a drop-in for `nvngx_dlssg.dll` with any loader that calls it directly. Put `libxess_fg.dll` next to
it.

## Building

Visual Studio 2026 (v145 toolset) and CMake on PATH. Clone with `--recursive` (or run
`git submodule update --init --recursive`), open `dlssg-to-xefg.sln` and build Release x64. The output lands in
`bin\Release`.

This fork's code is in the `Tuned*` files of `src` and in `src/shaders/tuned`, which has the shaders, the headers made
from them (committed, so building the dll doesn't need a shader compiler) and the `build_*.py` scripts that make them.
What it changes in the original's files: `git diff ba2f839 -- src`.

## License

GPLv3, see [LICENSE](LICENSE), as the original. Modified from FakeMichau's build 26, with changes from builds 27, 28 and 29, by Valarck in
December 2026.
