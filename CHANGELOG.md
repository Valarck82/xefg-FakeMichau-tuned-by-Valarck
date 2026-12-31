# Changelog

The first entry is the next release: pushing it to `valarck` publishes the zip that was built from the same source in
`testing`, with these notes.

## Build 37+vlck v25 test (build 131)

Only to be tried, not published.

- **ACO on RDNA 3 and RDNA 4** (Windows, DX12), off by default in **Advanced → ACO**: the networks run on the kernels of
  [Overclockers' XeFG-Native-ACO](https://github.com/Overclockers/XeFG-Native-ACO), compiled from their source. All credit for them goes to
  Overclockers. Their project is derived from FakeMichau's dlssg-to-xefg. The plugin still compares them with the regular shaders, and keeps
  the faster. On a tester's RX 9070 the U-Net was faster with them, and the two flow networks weren't, so those stay on the regular ones.
- **Their final step too**: the U-Net's last layer and the composition of the image run in one kernel, also by Overclockers, adapted to this
  plugin. It's used only after its image has been compared with the regular one's and it has been measured faster. With **Cleaner UI** on, or
  with the U-Net at a lower resolution in **Lossy options**, that step stays on the regular shaders and the rest of ACO keeps working. Not
  measured on a GPU yet.
- **Their safe direct output, at 3X and up**: with ACO on and Cleaner UI off, the composition writes the generated frame straight into the
  game's output. Whenever it hasn't, the frame is copied as in build 130.
- The menu says **ACO: measuring** while it's comparing both.
- The menu says when ACO isn't faster on your GPU and the regular shaders run.
- **3X and up on DX12**: every generated frame now goes through the plugin's own textures and is copied, except as above. It's meant for a frozen image that
  alternated with the game in Wuthering Waves on an RX 9070. Not confirmed yet.
- **NVIDIA on DX12**: **Keep driver optimization on** is now off by default. If you used the switch before, your choice stays. The warp's
  network weights are now declared constant, so the driver can optimize it without that option. Not measured yet.

## Build 37+vlck v25 (build 127)

- **Scopes and binoculars**: when one opens, Cleaner UI learns its marks and thin lines a little sooner, up to about one rendered frame in
  our simulations, so they show double for a shorter moment. The first generated frames after opening one can still show them double.
- **AMD cards on Linux with D4R**: Auto picks the right variant again, such as Coop matrix on RDNA 3 and RDNA 4. The card was taken for an
  NVIDIA one, so Auto tried Cuda and ended on Stock. Reported by burton0126.
- Everything else is the same as in v24.1.

## Build 37+vlck v24.1 (build 126)

- **Vulkan games on Windows with an RDNA 2 card**: frame generation could take about twice the GPU time since v23, when Auto started picking
  DP4a there. It now runs kernels made for AMD's Windows driver. On an RX 6600 they took 22% less time than XeFG's own shaders. By
  FakeMichau, from his Build 37, and measured by him.
- **RDNA 3 and RDNA 4 in Vulkan games on Windows**: Auto no longer picks DP4a where the matrices can't run, as nobody has timed it there. It
  can still be picked by hand. Also by FakeMichau, from his Build 37.
- **NVIDIA on DX12**: v24 could take more GPU time on some RTX cards, because it no longer asked the driver to keep optimizing shaders. It
  asks again, as v23.1 did. On a tester's RTX 5080, that's 0.56 ms per generated frame instead of 0.86, and 210 FPS instead of 205 at 3X. It
  also affects the game's shaders, so at 2X it may cost a little: 145 FPS instead of 147 there. If you play at 2X or get fewer FPS than you
  should, try turning off **Keep driver optimization on** in **Advanced**. An old `DriverOptimizes` in the ini is ignored.
- Everything else is the same as in v24.

## Build 36+vlck v24 (build 124)

- **Scopes and binoculars**: Cleaner UI now keeps the marks and thin lines of a reticle whole and single in the generated frames while the
  camera turns, also when the game draws them in its HUD-less image too, as S.T.A.L.K.E.R. 2 does. It works in any game that gives that
  image, in DX12 and on RADV. It takes a little more GPU time only while there are such lines on the screen.
- **Marks of another color**: that also goes for a mark whose color a mod such as RenoDX changes only in the shown image, as the red "^" of
  S.T.A.L.K.E.R. 2's binoculars. For a moment after a scope opens, its thin lines can still show twice.
- **Soft black borders and see-through gun sights**, as the border of those binoculars and some sights in Cyberpunk 2077, are left as XeFG
  makes them.
- **Menus with RenoDX or ReShade**: opening a menu no longer makes Cleaner UI learn the image's colors again from the start, which could
  leave it off for half a minute after each one.
- **Cleaner UI with film grain** or another small effect over the HUD-less image: it now adapts to that change too.
- **Quality tweaks and Performance tweaks are always on** and no longer in the menu, as FakeMichau did in his own version. If you had them
  off, they are on now. Cleaner UI and Sharper motion are still in **Advanced**. To compare without them, set `DLSSG_TO_XEFG_TWEAKS=0`, a
  variable from FakeMichau's version.
- **Better image in Monster Hunter Wilds**, by FakeMichau from his Build 36, and in other games that give a lens distortion field: less
  ghosting near the edges of the screen. It takes a little GPU time only in those games.
- **Status** now shows what Cleaner UI is doing. Hover over the line for the details. On vkd3d-proton it also says whether XeFG runs on its
  Vulkan device or on its D3D12.
- **Intel GPUs**: turning on Cleaner UI now also turns on the two warp optimizations, which still start off there.
- **Crash at start fixed** when the path of `libxess_fg.dll` has letters that the system's code page doesn't have. By FakeMichau from his
  Build 35.
- **3X and up**: a possible crash is fixed with Direct output on and MFG copies off.
- **Cleaner UI on Vulkan and vkd3d-proton**: its buffers now start empty, and a missing wait between two of its steps is added. Depending on
  the driver, either could leave it off or leave wrong tiles.
- **Less video memory with Direct output**: about 15 MB at 1440p and 33 MB at 4K.
- **Cleaner UI** follows small changes of the window's size, and frees the memory of the size before.
- **Vulkan games**: markers that cross the middle of the screen no longer show twice with Cleaner UI. By FakeMichau.
- **ACO on DX12** (RDNA 2 on Windows) is on by default again. It can stutter in the first seconds after it's turned on, and it can be turned
  off in **Advanced**. If you had it saved, your choice stays.
- **NVIDIA on DX12**: the driver is no longer asked to keep optimizing shaders while frame generation runs, since that also affects the game
  and may lower its frame rate. The ini key `DriverOptimizes` is gone.
- **Show Cleaner UI detection**, in **Debug**: colors what Cleaner UI took for interface in the generated frames, to help report a problem. It's
  not saved. The idea is FakeMichau's Show, and in the Vulkan games where that version of Cleaner UI runs it's still that one.
- **Log**: the one of the session before is kept as `dlssg_to_xefg_intel_is_better.previous.log`.

## Build 34+vlck v23.1 (build 121)

- **Cleaner UI is faster**, with the same image as in v23, in games that give a HUD-less image, in DX12 and on RADV. Finding where the UI
  that moves went takes much less GPU time. On an RX 6700M at 1440p that is about 0.1 ms less per real frame in a test scene where a
  little of the UI moves. The more of it moves, the more it saves, and UI that stays in its place takes the same as before.

## Build 34+vlck v23 (build 120)

- **Cleaner UI has been reworked** for games that give a HUD-less image, in DX12 and on RADV. It takes less GPU time: on an RX 6700M
  at 1440p and 2×, 0.27 instead of 0.33 ms per real frame with little UI, and 0.77 instead of 1.21 with a lot of it. Only a very large
  scope over little UI takes slightly more than before.
- **Scopes and binoculars**: the reworked Cleaner UI also cleans the lines that a game draws in its HUD-less image too, which leave fewer
  broken pieces and copies while the camera turns.
- **UI that a game also draws in its HUD-less image**, as Borderlands 4 does, keeps its icons and bars whole. The ends of health bars and
  names that move are cut off less often.
- **ACO (RDNA 2, Windows DX12)** is now optional while it gets more testing. You can turn it on in **Advanced**.
- **Vulkan games on Windows with AMD**, by FakeMichau from his Build 34: Auto now picks DP4a on RDNA 2, and on RDNA 3 and RDNA 4 where
  the matrices can't run.
- **Faster splat** now also works together with FakeMichau's Sharper motion, in Vulkan games outside RADV.

## Build 33+vlck v22.1 (build 118)

- **RDNA 3 and RDNA 4**: **U-Net resolution** in **Lossy options** now offers 1/2 with the WMMA and Coop matrix variants,
  on DX12 and Vulkan.
- **Side frames' U-Net at 1/2 (3X and up)**, also in **Lossy options**, now works with those variants too.

## Build 33+vlck v22 (build 117)

- **Vulkan games**, except on RADV, now use FakeMichau's Sharper motion and Cleaner UI passes instead of Valarck's, against the
  columns of black pixels reported in Indiana Jones and DOOM: The Dark Ages, which still need confirming there.
  Tested in Baldur's Gate 3 on an RX 6700M at 3×, 4× and 6×.
  **Changing the resolution during play in a Vulkan game has not been tested in a game.**
- **Show**, by FakeMichau, sits next to Cleaner UI in Advanced and colors the UI found in the generated frames.
  It appears only in Vulkan games where his Cleaner UI runs.
- **RDNA 4 on Windows DX12** uses FakeMichau's newer network kernels from his Build 33, which wait less for memory.
  A tester of his measured about 2.5 to 2.8% less GPU time on an RX 9070 XT.
- Valarck's **Cleaner UI**, in DX12 games and on RADV, keeps marks that move with the scene whole, such as the eye icon in Control Resonant,
  without holes, copies or rough edges. This was checked in an offline reproduction and still needs confirming in game.
- **NVIDIA RTX**: the driver optimization now stays requested while frame generation runs, so its GPU time should no longer
  rise after a while. It goes back to the driver's default when frame generation stops.
  This still needs confirming on an RTX card.
- **NVIDIA RTX with Cuda**: **U-Net resolution** in Lossy options now offers 1/2, also for the side frames only.
- **RDNA 2 on Windows DX12**: ACO now covers the fusion U-Net too. The plugin compares times of the same generated frame
  and keeps the faster kernels. RDNA 2 also goes back to its own motion map.
- The **GPU time** line in the menu stays in place when you change a setting.
- The README now says that OptiScaler v10 is needed. The 0.9 releases can't load this mod.

## Build 31+vlck v21 (build 110)

- **Cleaner UI** keeps Valarck's implementation. When a game sends a temporary mismatch through NVNGX,
  the plugin checks the HUDless image again sooner. It clears old validation data after scene changes or grid resizes.
  The moving eye icon in Control Resonant at 30 FPS and 6× remains unverified.
- **Advanced → ACO** is now exclusive to supported RDNA 2 GPUs on native Windows DX12.
  With Quality tweaks and DP4a enabled, the plugin times the coarse and refinement flow passes and chooses
  between compatible ACO and DXIL kernels during play. You can toggle ACO and save your preference.
- **Linux and Proton** ignore the saved ACO switch. RADV keeps its own shader compiler settings.
- Selected changes from [FakeMichau's Build 31](https://github.com/FakeMichau/dlssg-to-xefg/commit/39dcd733fa6069ce0122d3a7638ce6b3fb0736e8)
  optimize network convolutions on RDNA 4 and motion processing on supported RDNA 2, 3 and 4 GPUs.
  They also correct the formats of DX12 texture copies and release unused upsampling buffers after sustained inactivity.
- The **GPU timer** shows three decimal places and clears previous samples when you switch ACO or calibration finishes.

## Build 30+vlck v20.1 (build 105)

- **Cleaner UI** checks the game's HUDless image again sooner after a temporary mismatch through NVNGX.
  It clears stale validation data on scene breaks and when the tile grid changes.
  It still rejects mismatched images and keeps automatic UI detection off on this path to avoid trails.
- **Advanced → ACO** lets you switch dedicated RDNA 2 kernels on or off during play.
  It starts on where supported and remembers your choice independently of the other quality settings.
  On Linux this switch controls the plugin kernels. RADV still chooses its own compiler.
- **RDNA 2 on Windows DX12** can now use ACO for six coarse flow passes as well as six refinement passes.
  If pipeline creation fails, the coarse net falls back to DXIL. Refinement tries the v20 kernel before DXIL.
- **RDNA 2 on Linux with RADV** uses a lower-register last layer for unscaled U-Net inputs up to 1280×720.
  Larger inputs keep the previous kernel.
- Validation covered synthetic HUDless inputs and RADV shader comparisons on an RX 6700M.
  The new Windows ACO objects were checked offline. Native Radeon execution and the moving eye icon in
  Control Resonant have not been verified in game. Disable **ACO** in Advanced if you encounter issues.

## Build 30+vlck v20 (build 104)

- Open **Advanced** for **Cleaner UI** and **Sharper motion**. Both start enabled where supported and remember
  your individual choices when you switch Quality tweaks off and back on.
- Unchecking **Lossy options** stops all three reuse modes, U-Net downscaling, half-size side frames and Faster splat.
  Rechecking it restores your preset. **Maximum savings** and **Restore defaults** only affect the lossy group.
  Closing Advanced leaves the settings alone and shows a warning if any lossy effects are selected.
- RDNA 2 on Linux with RADV uses packed integer arithmetic for the separate U-Net upsample on the full ACO product path.
  The original upsample stays available. The plugin imports its compatible shader cache once per device.
- RDNA 2 on Windows DX12 reuses the six ACO refinement argument tables while the buffers and constants match.
  It keeps the DXIL fallback. The native GPU instructions have not changed.
- Selected fixes from [FakeMichau's Build 30](https://github.com/FakeMichau/dlssg-to-xefg/commit/8a280d95fdbab0e592e1972ecfe09fe182e97f9c)
  cover jitter after resizing inputs, stale letterbox pixels, Intel pipeline restoration, CUDA detection under Proton,
  Vulkan GPU completion tracking, failed self-tests and the RADV RDNA 3/4 dot-product fallback.
  This fork keeps models 15 and 16, LinAlg and its existing warp and UI paths.

## Build 29+vlck v19.1 (build 103)

- Restored FakeMichau's Build 29 behavior for **Model**. Intel GPUs always show the selector, including the multi-frame
  model 15 where supported. Other GPUs show it only when model 16 is available.
- **Variant**, automatic model selection and frame generation are unchanged from v19.

## Build 29+vlck v19 (build 102)

Based on FakeMichau's Build 26, with changes from Builds 28 and 29.

- **Quality tweaks** is on by default. It groups the recommended optimizations with **Sharper motion** and **Cleaner UI** where available.
- **Performance tweaks** is also on by default. It reduces motion vector and depth resolution where supported.
  Turn it off if moving edges lose detail. Compatible models share flow networks at 3x and above independently of this switch.
- **Model** and **Variant** are visible together. **Lossy options** opens the extra controls, including **Maximum savings**.
  **Debug** keeps just the debug lines and per-dispatch logging.
- **ACO** runs automatically on compatible RDNA 2 GPUs with Quality tweaks and DP4a. Look for ACO next to the active variant.
  Windows DX12 uses native refinement kernels. Linux with RADV uses optimized flow and U-Net kernels on vkd3d-proton's Vulkan device.
  Other GPUs retain their existing paths.
- Hardware coverage is still limited. If you encounter problems with ACO, switch **Quality tweaks** off and include your GPU, driver and plugin log in the report.

## Build 29+vlck v18.2 (build 101)

Based on FakeMichau's Build 26, with changes from Builds 28 and 29.

Changes since v18.1:

- With the `Stock` variant, **Reuse coarse flow net**, **Reuse refinement flow net** and **Reuse U-Net deep layers** now work too: the U-Net
  one only at 2X, the two flow nets' at any multiplier.
- With the `Stock` variant, **U-Net resolution** at 1/2 and **Side frames' U-Net at 1/2 (3X and up)** now work too.

## Build 29+vlck v18.1 (build 98)

Based on FakeMichau's Build 26, with changes from Builds 28 and 29.

Changes since v18:

- NVIDIA on DX12: fixed frame generation staying slower than it should for a whole session in some games. The driver could give up on
  optimizing the shaders of **Rewritten warp** while the CPU was busy. Now it's asked to finish, automatically.

## Build 29+vlck v18 (build 96)

Based on FakeMichau's Build 26, with changes from Builds 28 and 29.

Changes since v17:

- No more ghosting around hands and other moving things with ReShade add-ons such as RenoDX, as in S.T.A.L.K.E.R. 2. From FakeMichau's
  build 29.
- Fewer dark dots on surfaces that come nearer or turn fast, and fewer double images of thin objects, in games with motion vectors smaller
  than the output. From FakeMichau's build 29.
- **Cleaner UI**'s fallback (games with no HUDless from nvngx or working HUDFix) keeps texts and icons clean when something of their own
  color, such as a bright sky, passes behind them.

## Build 28+vlck v17 (build 95)

Based on FakeMichau's Build 26, with changes from Build 28.

Changes since v16.1:

- **Cleaner UI**'s fallback (games with no HUDless from nvngx or working HUDFix) no longer leaves a halo around the character, or blocks
  next to the UI on very fast camera turns.

## Build 28+vlck v16.1 (build 93)

Based on FakeMichau's Build 26, with changes from Build 28.

Changes since v16:

- **Cleaner UI** goes only by the image without UI that the game gives through nvngx, where there's one, and no longer looks for the UI on
  its own there. It left ghosting around the character while the camera turned with no UI on the screen, also after an alt-tab.

## Build 28+vlck v16 (build 92)

Based on FakeMichau's Build 26, with changes from Build 28.

Changes since v15:

- **Cleaner UI** cleans more in games that don't give an image without UI, above all icons and translucent panels. It now makes that image
  itself, from what it has learnt of the UI in the frames before.
- With mods that change the colors, such as RenoDX, **Cleaner UI** goes back sooner to the game's image without UI after a menu or a
  loading screen.
- **Rewritten warp**, **Optical warp in composition** and **Cleaner UI** no longer stay off on DX12 until the game is started again when
  you change to another frame generation in OptiScaler and come back.
- **Sharper motion** no longer leaves specks on the UI's letters, lights and edges where it runs in a pass of its own. From FakeMichau's
  build 28.
- **Variant** is always on Auto when the game starts. Another pick lasts until the game is closed.

## Build 26+vlck v15 (build 91)

Changes since v14:

- **Cleaner UI** moves a bar that jumps when the camera turns as a whole, so it comes out cut or double less often.
- The menu no longer shows for a moment that **Cleaner UI** isn't running when it is.
- Depth that comes as `R32_UINT`, as in Cyberpunk 2077, is read as the floats it holds. From FakeMichau's build 27.
- **Dump XeFG shaders** is gone from the menu.

## Build 26+vlck v14 (build 90)

Changes since v13:

- **Cleaner UI** learns the color changes that mods such as RenoDX make after the game gives its image without UI, to go on using that
  image. When it still doesn't match, the menu says so and names the ReShade add-ons that are loaded.
- **Cleaner UI** goes back to the game's image within seconds after a loading screen or a menu.
- **Cleaner UI**: texts placed in the world stay whole while the camera turns, and a crosshair under them no longer goes along with
  them.

## Build 26+vlck v13 (build 89)

Changes since v12:

- **Cleaner UI** no longer leaves squares in translucent panels, nor in those that blur what is behind them.
- **Cleaner UI**: maps that turn, numbers that change, and UI that fades or that comes and goes at once are cleaner in the generated
  frames.
- **Cleaner UI** no longer drops the game's image without UI because of markers or names that float in the world.
- The menu and the log say why the image without UI isn't used.
- What **Apply recommended** sets is now on by default. What you have saved stays as it is, and **Defaults (original)** still turns
  everything off.
- On Intel GPUs, **Optical warp in composition** and **Rewritten warp** start off. They can be turned on in the menu.
- The two lists of speed-ups show in the menu with **Advanced** checked. What was on stays on while they're hidden.
- **Apply maximum savings** is now called **Apply maximum savings (lossy)**.

## Build 26+vlck v12 (build 88)

Changes since v11.6:

- **Cleaner UI** goes by the image without UI that many games give, instead of guessing which parts of the picture are UI. Crosshairs,
  texts, bars and maps stay sharp and in their place in the generated frames while the camera moves.
- **Cleaner UI** follows UI that sways with the camera, so its letters no longer come out double or cut.
- **Cleaner UI** can use the image of OptiScaler's **HUDFix**, with **FG Input** at `OptiFG (Upscaler)`.
- **Cleaner UI** still finds the UI on its own where there's no such image or it isn't usable. The menu and the log say which one it's
  using.
- **Cleaner UI** turns on **Optical warp in composition** and **Rewritten warp** by itself, which it needs.
- **Cleaner UI**: a small dot crosshair in the center of the screen no longer leaves most of its copy next to it.
- **Cleaner UI**, **Rewritten warp** and **Optical warp in composition** now work with MFG Unlocker installed.
- A `libxess_fg.dll` placed next to this plugin's dll is now used before the one that comes with the game.
- New folder, `custom\dlssg-to-xefg-vlck`, so that FakeMichau's original can be installed too. It shows as `dlssg-to-xefg-vlck` in **FG
  Nvngx**, and doesn't replace v11.7 or older: see
  [how to update](https://github.com/Valarck82/xefg-FakeMichau-tuned-by-Valarck#updating-from-v117-or-older).
- New version names: FakeMichau's build that it starts from, plus this fork's own number. The menu and the log show the name, the date
  and the commit.

## v11.7 (build 82)

Changes since v11.6:

- **Cleaner UI**, **Rewritten warp** and **Optical warp in composition** now work with MFG Unlocker installed (DX12).
- **Cleaner UI**: a small dot crosshair in the center of the screen no longer leaves most of its copy next to it.
- A `libxess_fg.dll` placed next to this plugin's dll is now used before the one that comes with the game.

## v11.6 (build 81)

The same as v11.5, with one change:

- **Cleaner UI**: minimaps that scroll, like the one in Persona 3 Reload, get far fewer specks and broken edges. Very fast
  scrolling still shows some.

## v11.5 (build 80)

The same as v11, with one change:

- **Cleaner UI**: with a light that goes with the camera, like the flashlight in STALKER 2, the dark disc that was left next to
  the aiming dot is now much fainter.

## v11 (build 79)

Now based on FakeMichau's build 26. **This build hasn't been tested on a real GPU yet.** If something goes wrong, v10 is still
in the releases, and `dlssg_to_xefg_intel_is_better.log`, next to the dll, says what: logs are very welcome.

**Fixed**

- **Frame generation failed on every frame in games that give depth and motion vectors of different sizes**, as in Stellar
  Blade with OptiFG and in Silver Palace. Now both get the same size before XeFG has them.
- **Cleaner UI** no longer takes a soft light that goes with the camera, like the flashlight in STALKER 2, for interface.
  Crosshairs stay whole on top of one, and fewer traces are left when a menu is closed with the camera still.
- After a pause in frame generation, such as a menu, the first generated frame no longer mixes in the image from before it.
- If a shader can't be created on a GPU, only the option that uses it is turned off. In v10 some took others with them.
- Several smaller fixes, among them for games that change resolution or create their graphics device again.

**New, from build 26**

- **CUDA** for Nvidia RTX cards: XeFG's networks run on their tensor cores, on DX12 and Vulkan.
- **16-bit HDR** (scRGB) games get generated frames.
- **Better edges on moving things** in games with inverted depth and an upscaler.
- New shaders for RDNA 4.
- **Reduced MVs and depth** goes down to half the output resolution also with an upscaler, up to 1.9x.
- **Model**, on Intel GPUs, or with a file of Intel's on the others, picks which of XeFG's networks runs.

**Changed in the menu**

- *Wave matrices* is now called **Variant**, and *Int8 dot products*, **DP4a**. *Network port* is gone: turning it off is now
  *Stock* in Variant. Your saved settings still work.
- **Faster splat** is no longer part of *Apply recommended*: with it on, you don't get those better edges. If you had it on,
  press *Apply recommended* again or turn it off by hand.
- The reuse of the flow nets and the U-Net also works with CUDA. *U-Net resolution* and *Faster networks* don't.
- **Measure and save frames** locks the options that it turns on and off while it measures.
- The original's new *Tweaks* switch isn't here: its three options are still separate, with *Sharper motion* and *Reduced MVs
  and depth* off until you turn them on.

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
