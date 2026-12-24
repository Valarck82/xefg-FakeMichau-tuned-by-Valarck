#include "Plugin.h"
#include "Log.h"
#include "NetworkPort.h"
#include "Timing.h"
#include "Util.h"
#include "XeFG.h"
#include "optiscaler_plugin.h"

#include <algorithm>
#include <cstdlib>
#include <format>
#include <string_view>
#include <mutex>
#include <string>

namespace
{
	const OptiPluginApi* api = nullptr;
	OptiPlugin* self = nullptr;

	std::mutex mutex;
	Plugin::Status status;
	ULONGLONG reportedAt = 0;

	// No real frame for this long and frame generation is off
	constexpr ULONGLONG IdleAfterMs = 1000;

	// DLSSG_TO_XEFG_SHARE_FLOWS, DLSSG_TO_XEFG_HALF_INPUTS and DLSSG_TO_XEFG_SHARP, 0 or 1, set the tab's switches
	// before OptiScaler's settings are read, for runs without the menu
	const bool environmentRead = []
		{
			char setting[8]{};
			if (GetEnvironmentVariableA("DLSSG_TO_XEFG_SHARE_FLOWS", setting, sizeof(setting)))
				Plugin::options.shareFlows = setting[0] != '0';
			if (GetEnvironmentVariableA("DLSSG_TO_XEFG_HALF_INPUTS", setting, sizeof(setting)))
				Plugin::options.halfInputs = setting[0] != '0';

			// The speed-ups' variables, the same way
			const auto every = [&](const char* name, std::atomic<int32_t>& option)
				{
					if (GetEnvironmentVariableA(name, setting, sizeof(setting)))
						option = std::clamp(atoi(setting), 1, 6);
				};
			every("DLSSG_TO_XEFG_DEEP_REUSE", Plugin::options.deepReuse);
			every("DLSSG_TO_XEFG_COARSE_REUSE", Plugin::options.coarseReuse);
			every("DLSSG_TO_XEFG_REFINE_REUSE", Plugin::options.refineReuse);
			if (GetEnvironmentVariableA("DLSSG_TO_XEFG_REUSE_MOTION", setting, sizeof(setting)))
				Plugin::options.reuseMotion = std::clamp(float(atof(setting)), 0.0f, 0.05f);
			if (GetEnvironmentVariableA("DLSSG_TO_XEFG_DIRECT_OUTPUT", setting, sizeof(setting)))
				Plugin::options.directOutput = setting[0] == '0' ? 0 : setting[0] == '1' ? 1 : 2;
			if (GetEnvironmentVariableA("DLSSG_TO_XEFG_PROFILE", setting, sizeof(setting)))
				Plugin::options.profile = setting[0] == '1';
			if (GetEnvironmentVariableA("DLSSG_TO_XEFG_DUMP", setting, sizeof(setting)))
				Plugin::options.dumpShaders = setting[0] == '1';
			// 75 or 3/4, 50 or 1/2; anything else full
			if (GetEnvironmentVariableA("DLSSG_TO_XEFG_UNET_SCALE", setting, sizeof(setting)))
			{
				const std::string_view value = setting;
				Plugin::options.unetScale = value == "75" || value == "3/4" ? 1 : value == "50" || value == "1/2" ? 2 : 0;
			}
			// 0 or 1
			if (GetEnvironmentVariableA("DLSSG_TO_XEFG_REUSE_STAGGER", setting, sizeof(setting)))
				Plugin::options.reuseStagger = setting[0] == '1';
			// 0 or 1
			if (GetEnvironmentVariableA("DLSSG_TO_XEFG_UNET_SIDE_HALF", setting, sizeof(setting)))
				Plugin::options.unetSideHalf = setting[0] == '1';
			if (GetEnvironmentVariableA("DLSSG_TO_XEFG_SHARP", setting, sizeof(setting)))
				Plugin::options.sharpBlend = setting[0] != '0';
			return true;
		}();

	void Green(const char* text) { api->TextColored(0.45f, 0.85f, 0.45f, 1.0f, text); }
	void Red(const char* text) { api->TextColored(1.0f, 0.45f, 0.4f, 1.0f, text); }

	void DrawStatus()
	{
		// The evaluations are timed while someone looks at the result
		Timing::TabDrawn();

		Plugin::Status current;
		bool active;
		{
			std::scoped_lock lock(mutex);
			current = status;
			active = reportedAt != 0 && GetTickCount64() - reportedAt < IdleAfterMs;
		}

		const auto state = XeFG::State();
		auto logTooltip = [] { api->ItemTooltip(ThisModulePath().replace_extension(L".log").string().c_str()); };

		api->Section("Status");

		if (state == XeFG::LoadState::Failed)
		{
			Red("No compatible libxess_fg.dll");
			logTooltip();
		}
		else if (active && current.failed && current.fp16)
		{
			Red("16-bit HDR isn't supported");
			api->Text("XeFG only supports SDR and HDR10, switch the game to one of them");
		}
		else if (active && current.failed)
		{
			Red("XeFG couldn't start");
			logTooltip();
		}
		else if (active)
		{
			Green(std::format("Generating {}x", current.generatedFrames + 1).c_str());
			api->Text(std::format("{}x{} \xC2\xB7 {}", current.width, current.height,
				current.hudless ? "HUDless UI" : "UI interpolated").c_str());
		}
		else
		{
			api->TextDisabled("Idle");
		}

		if (state != XeFG::LoadState::Loaded)
			return;

		const auto& library = XeFG::Library();
		auto line = std::format("XeFG {}.{}.{}", library.major, library.minor, library.patch);

		if (active && !current.failed)
		{
			// The default network, as far as the port's kernels don't run it instead of XeFG's shaders
			const uint32_t ported = current.xmxNetwork ? 0 : NetworkPort::PortedParts();
			line += current.xmxNetwork ? " \xC2\xB7 XMX network" : ported == NetworkPort::Parts ? " \xC2\xB7 network port"
				: ported ? std::format(" \xC2\xB7 network port ({} of {} parts)", ported, NetworkPort::Parts)
				: " \xC2\xB7 default network";
			if (current.waveMatrix == WaveMatrix::Path::AmdIntrinsics)
				line += " \xC2\xB7 WMMA (AMD)";
			else if (current.waveMatrix == WaveMatrix::Path::LinAlg)
				line += " \xC2\xB7 WMMA (LinAlg)";
			else if (current.waveMatrix == WaveMatrix::Path::CooperativeMatrix)
				line += " \xC2\xB7 cooperative matrices";
			else if (current.waveMatrix == WaveMatrix::Path::DotProduct)
				line += " \xC2\xB7 int8 dot products";
		}

		api->Text(line.c_str());
		api->ItemTooltip(std::format("{}\n{}", library.path.string(),
			library.knownBuild ? "Known build" : "Functions found by scanning").c_str());

		if (const auto time = Timing::Get(); active && !current.failed && time.generated)
		{
			api->Text(std::format("GPU time: {:.2f} ms per fake frame, {:.2f} ms per real frame", time.perGenerated,
				time.perReal).c_str());
			api->ItemTooltip("What frame generation takes on the GPU, the average of the last 60 real frames.\n"
							 "Measured while this menu is open. Compare settings with this, not with the frame rate.");
		}

		if (const auto progress = NetworkPort::Progress(); progress.total)
		{
			api->Text(std::format("Network port: preparing kernels {}/{}", progress.done, progress.total).c_str());
			api->ItemTooltip("Generated frames use XeFG's own shaders until the port's kernels are compiled");
		}
	}

	void DrawSettings()
	{
		const auto& offers = Plugin::offers;
		api->Section("Settings");

		const bool noXmx = Plugin::xmx == Plugin::Xmx::Unsupported;
		bool xmxNetwork = Plugin::options.xmxNetwork && !noXmx;

		api->Disabled(noXmx);

		if (api->Checkbox("XMX network", &xmxNetwork))
		{
			Plugin::options.xmxNetwork = xmxNetwork;
			api->SetBool(self, "XmxNetwork", xmxNetwork);
		}

		api->ItemTooltip(noXmx ? "Only for Intel GPUs with XMX, on DX12"
							   : "XeFG's network for Intel GPUs with XMX.\nOff uses the one every other GPU gets.");
		api->Disabled(false);

		const bool noAmd = Plugin::amdIntrinsics == Plugin::Xmx::Unsupported;
		const bool noLinAlg = Plugin::linAlg == Plugin::Xmx::Unsupported;
		const bool noCooperative = Plugin::cooperativeMatrices != Plugin::Xmx::Supported;
		const bool noDot = Plugin::dotProducts != Plugin::Xmx::Supported;
		const bool none = noAmd && noLinAlg && noCooperative && noDot;
		bool networkPort = Plugin::options.networkPort;

		api->SameLine();
		api->Disabled(none);

		if (api->Checkbox("Network port", &networkPort))
		{
			Plugin::options.networkPort = networkPort;
			api->SetBool(self, "NetworkPort", networkPort);
		}

		api->ItemTooltip(none
			? "Needs int8 wave matrices or dot products, see Wave matrices"
			: "Runs whole parts of the default network with dlssg-to-xefg's own kernels on the wave matrices\n"
			  "picked below (the flow nets and the fusion U-Net), same output. Off: XeFG's shaders for them.");

		// The API's own ways only: Off and Auto, then AMD intrinsics and LinAlg on D3D12, cooperative matrices on Vulkan,
		// and int8 dot products on both
		using Plugin::WaveMatrices;
		const bool vulkan = Plugin::vulkan;
		const char* const d3d12Items[] = { "Off", "Auto", "AMD intrinsics", "LinAlg (SM 6.10)", "Int8 dot products" };
		const bool d3d12Disabled[] = { false, none, noAmd, noLinAlg, noDot };
		const char* const vulkanItems[] = { "Off", "Auto", "Cooperative matrices", "Int8 dot products" };
		const bool vulkanDisabled[] = { false, noCooperative && noDot, noCooperative, noDot };
		const int32_t dotItem = vulkan ? 3 : 4;
		const auto picked = Plugin::ForApi(Plugin::options.waveMatrices, vulkan);
		auto item = picked == WaveMatrices::CooperativeMatrix ? 2 : picked == WaveMatrices::DotProduct ? dotItem
			: static_cast<int32_t>(picked);

		if (api->Combo("Wave matrices", &item, vulkan ? vulkanItems : d3d12Items, vulkan ? 4 : 5,
			vulkan ? vulkanDisabled : d3d12Disabled))
		{
			const auto value = vulkan && item == 2 ? WaveMatrices::CooperativeMatrix
				: item == dotItem ? WaveMatrices::DotProduct : static_cast<WaveMatrices>(item);
			Plugin::options.waveMatrices = value;
			api->SetInt(self, "WaveMatrices", static_cast<int32_t>(value));
		}

		api->ItemTooltip(none
			? "Only for GPUs with int8 wave matrices, default network. DX12: AMD's driver extension (RDNA3, RDNA4)\n"
			  "or Shader Model 6.10 LinAlg (needs the 1.621 Agility SDK, OptiScaler's FsrAgilitySDKUpgrade).\n"
			  "Vulkan: VK_KHR_cooperative_matrix with VK_EXT_cooperative_matrix_maintenance1.\n"
			  "Both: int8 dot products (DX12: Shader Model 6.6)"
			: vulkan
			? "Runs the default network's flow nets and fusion U-Net on int8 cooperative matrices\n"
			  "or int8 dot products (the network port's kernels), same output.\n"
			  "Auto: cooperative matrices where they're there, else dot products on RDNA2 (RADV).\n"
			  "Off uses XeFG's own shaders. Recreates XeFG's context."
			: "Runs the default network's heaviest convolutions on int8 wave matrices, or its flow nets and\n"
			  "fusion U-Net on int8 dot products (the network port's kernels), same output.\n"
			  "Auto: dot products on RDNA2, else AMD's driver extension where it's there, else LinAlg.\n"
			  "Off uses XeFG's own shaders. Recreates XeFG's context.");
		api->Disabled(false);

		// Only there on vkd3d-proton whose Vulkan device runs the network port's kernels
		if (Plugin::vkd3dVulkanAvailable)
		{
			bool vkd3dVulkan = Plugin::options.vkd3dVulkan;

			if (api->Checkbox("Run on vkd3d-proton's Vulkan device", &vkd3dVulkan))
			{
				Plugin::options.vkd3dVulkan = vkd3dVulkan;
				api->SetBool(self, "Vkd3dVulkan", vkd3dVulkan);
			}

			api->ItemTooltip("XeFG runs on the Vulkan device behind vkd3d-proton's D3D12, on int8 cooperative\n"
							 "matrices or dot products. Off runs it on vkd3d-proton's D3D12, on that API's wave\n"
							 "matrices or dot products where it has them. Same output, Wave matrices below offers\n"
							 "the picked one's. Recreates XeFG's context.");
		}

		bool shareFlows = Plugin::options.shareFlows;

		if (api->Checkbox("Share flow nets between fake frames", &shareFlows))
		{
			Plugin::options.shareFlows = shareFlows;
			api->SetBool(self, "ShareFlows", shareFlows);
		}

		api->ItemTooltip("Improves performance at 3x and 4x but may introduce artifacting with objects that left\n"
						 "the screen between the two frames. Always active in 5x, 6x and constant fps mode.");

		// valarck: "Half-res MVs and depth" is in the Speed-ups section

		if (offers.defaultNetwork)
		{
			bool sharpBlend = Plugin::options.sharpBlend;

			if (api->Checkbox("Sharper motion", &sharpBlend))
			{
				Plugin::options.sharpBlend = sharpBlend;
				api->SetBool(self, "SharpBlend", sharpBlend);
			}

			api->ItemTooltip("Keeps the detail of moving textures, such as a road at speed, that XeFG blurs. Changes the image,\n"
							 "and makes every generated frame cost more. Costs the least with Optical warp in composition and\n"
							 "Rewritten warp on, with UI interpolation on or off. Not for the XMX network.");
			if (sharpBlend)
			{
				const int32_t active = Plugin::options.sharpActive;
				api->Text(active == 2 ? "Last generated frame: sharper, in the composition" : active ? "Last generated frame: sharper, in a pass "
					"of its own" : "Last generated frame: not sharper, or pending");
			}
		}

		// Without a HUDless image the UI is interpolated whatever the setting says
		const bool hudlessProvided = Plugin::hudlessProvided;
		bool uiInterpolation = !hudlessProvided || Plugin::options.uiInterpolation;

		// Grayed out while the UI isn't interpolated, exactly when "UI interpolation" below shows as off. It has nothing
		// to clean then. The setting stays as it was
		if (offers.cleanUi)
		{
			bool cleanUi = Plugin::options.cleanUi;
			api->Disabled(!uiInterpolation);

			if (api->Checkbox("Cleaner UI", &cleanUi))
			{
				Plugin::options.cleanUi = cleanUi;
				api->SetBool(self, "CleanUi", cleanUi);
			}

			api->ItemTooltip(!uiInterpolation
				? "Not needed: with UI interpolation off the UI isn't moved with the scene, so it leaves no copies to clean."
				: "Removes the faint copies that the game's UI (crosshair, map, texts) leaves beside it while the camera\n"
							 "moves, and keeps it sharper. Changes the image and adds a small pass per real frame. Needs Optical\n"
							 "warp in composition and Rewritten warp. For games without a HUDless image, or with UI interpolation on.\n"
							 "Not for the XMX network.");
			api->Disabled(false);
			if (!uiInterpolation)
				api->TextDisabled("Not needed: UI interpolation is off");
			else if (cleanUi)
				api->Text(Plugin::options.cleanUiActive ? "Last generated frame: UI cleaned" : "Last generated frame: UI not cleaned, or pending");
		}

		api->Disabled(!hudlessProvided);

		if (api->Checkbox("UI interpolation", &uiInterpolation))
		{
			Plugin::options.uiInterpolation = uiInterpolation;
			api->SetBool(self, "UiInterpolation", uiInterpolation);
		}

		api->ItemTooltip(hudlessProvided
			? "The UI is interpolated together with the scene. Turn off to take it from the game's\n"
			  "HUDless image instead, so it isn't warped, if that image is correct."
			: "The UI is interpolated together with the scene.\n"
			  "The game gives no HUDless image to take it from instead.");
		api->Disabled(false);
		// valarck: "Debug lines" moved to the Debug section (DrawDebug)
	}

	// This fork's speed-ups, all of them changeable while the game runs
	void DrawSpeedups()
	{
		const auto& offers = Plugin::offers;
		api->Section("Speed-ups (may reduce image quality)");
		api->TextColored(1.0f, 0.85f, 0.2f, 1.0f, "Possible image quality loss, use at your own risk");

		// Defaults: every speed-up off, what the original dlssg-to-xefg does. Recommended: only what preserves
		// the image, with everything of this section off
		const auto setStagger = [](bool enabled)
			{
				Plugin::options.reuseStagger = enabled;
				api->SetBool(self, "ReuseStagger", enabled);
			};
		const auto setInt = [](const char* key, std::atomic<int32_t>& option, int32_t value)
			{
				option = value;
				api->SetInt(self, key, value);
			};
		const auto setMfgCopies = [](bool enabled)
			{
				Plugin::options.mfgCopies = enabled;
				api->SetBool(self, "MfgCopies", enabled);
			};
		const auto setSideHalf = [](bool enabled)
			{
				Plugin::options.unetSideHalf = enabled;
				api->SetBool(self, "UNetSideHalf", enabled);
			};
		// What the tab says of the last frame, until there's another one: on native D3D12, without one of the two warps, nothing says so
		const auto nothingActive = []
			{
				Plugin::options.opticalActive = false;
				Plugin::options.fastWarpActive = 0;
				Plugin::options.columnSplatActive = false;
				Plugin::options.cleanUiActive = false;
			};
		const auto setOptical = [=](bool enabled)
			{
				nothingActive();
				Plugin::options.opticalCompose = enabled;
				api->SetBool(self, "OpticalCompose", enabled);
			};
		const auto setFastWarp = [=](bool enabled)
			{
				nothingActive();
				Plugin::options.fastWarp = enabled;
				api->SetBool(self, "Rdna2Warp", enabled);
			};
		const auto setFastNetworks = [](bool enabled)
			{
				Plugin::options.fastNetworks = enabled;
				api->SetBool(self, "FastNetworks", enabled);
			};
		const auto setSkipWaits = [](bool enabled)
			{
				Plugin::options.skipWaits = enabled;
				api->SetBool(self, "SkipWaits", enabled);
			};
		const auto setColumnSplat = [](bool enabled)
			{
				if (Plugin::options.columnSplat.exchange(enabled) != enabled)
					Log::Info("Faster splat: turned {} in the menu", enabled ? "on" : "off");
				Plugin::options.columnSplatActive = false;
				api->SetBool(self, "ColumnSplat", enabled);
			};

		if (api->Button("Apply recommended"))
		{
			setInt("DeepReuse", Plugin::options.deepReuse, 1);
			setInt("CoarseReuse", Plugin::options.coarseReuse, 1);
			setInt("RefineReuse", Plugin::options.refineReuse, 1);
			setInt("UNetScale", Plugin::options.unetScale, 0);
			setMfgCopies(true);
			setInt("DirectOutput", Plugin::options.directOutput, 2);
			// The camera turn guard at its default, for whoever turns a reuse on by hand
			Plugin::options.reuseMotion = 0.01f;
			api->SetFloat(self, "ReuseTurnStep", 0.01f);
			Plugin::options.halfInputs = false;
			api->SetBool(self, "HalfInputs", false);
			setStagger(false);
			setSideHalf(false);
			setOptical(true);
			setFastWarp(true);
			setFastNetworks(true);
			setSkipWaits(true);
			setColumnSplat(true);
		}
		api->ItemTooltip("Only the speed-ups that preserve image quality: Direct output, Optimize MFG copies, optical\n"
						 "warp in composition, rewritten warp, faster networks, skip unneeded waits and faster splat.\n"
						 "Turns off the ones that may reduce it.");
		api->SameLine();
		// The most saving of each option. The camera turn guard stays at its default: without it
		// reuses of 1 of every 6 doubled characters in fast turns
		if (api->Button("Apply maximum savings"))
		{
			setInt("DeepReuse", Plugin::options.deepReuse, 6);
			setInt("CoarseReuse", Plugin::options.coarseReuse, 6);
			setInt("RefineReuse", Plugin::options.refineReuse, 6);
			setInt("UNetScale", Plugin::options.unetScale, 2);
			setMfgCopies(true);
			setInt("DirectOutput", Plugin::options.directOutput, 2);
			Plugin::options.reuseMotion = 0.01f;
			api->SetFloat(self, "ReuseTurnStep", 0.01f);
			Plugin::options.halfInputs = true;
			api->SetBool(self, "HalfInputs", true);
			setStagger(true);
			setOptical(true); // the rewritten warp saves the most with it
			setFastWarp(true);
			setFastNetworks(true);
			setSkipWaits(true);
			setColumnSplat(true);
		}
		api->ItemTooltip("Reuses 1 of every 6 (staggered), U-Net 1/2, Direct output, Optimize MFG copies, reduced MVs\n"
						 "and depth, optical warp in composition, rewritten warp, faster networks, skip unneeded waits,\n"
						 "and faster splat. The most speed, and the most risk of soft edges and ghosting on moving things.");
		api->SameLine();
		if (api->Button("Defaults (original)"))
		{
			setInt("DeepReuse", Plugin::options.deepReuse, 1);
			setInt("CoarseReuse", Plugin::options.coarseReuse, 1);
			setInt("RefineReuse", Plugin::options.refineReuse, 1);
			setInt("UNetScale", Plugin::options.unetScale, 0);
			setMfgCopies(false);
			setInt("DirectOutput", Plugin::options.directOutput, 0);
			Plugin::options.reuseMotion = 0.01f;
			api->SetFloat(self, "ReuseTurnStep", 0.01f);
			Plugin::options.halfInputs = false;
			api->SetBool(self, "HalfInputs", false);
			setStagger(false);
			setSideHalf(false);
			setOptical(false);
			setFastWarp(false);
			setFastNetworks(false);
			setSkipWaits(false);
			setColumnSplat(false);
			Plugin::options.sharpBlend = false;
			api->SetBool(self, "SharpBlend", false);
			Plugin::options.cleanUi = false;
			api->SetBool(self, "CleanUi", false);
		}
		api->ItemTooltip("Everything as the original dlssg-to-xefg: every speed-up off.");

		// What this device or mode has no use for isn't shown (Plugin::Offers). The buttons above set those too: they do nothing meanwhile
		const auto every = [](const char* label, const char* key, std::atomic<int32_t>& option, const char* tooltip)
			{
				int32_t value = option;
				if (api->SliderInt(label, &value, 1, 6, value <= 1 ? "off" : "1 of every %d"))
				{
					option = std::clamp(value, 1, 6);
					api->SetInt(self, key, option);
				}
				api->ItemTooltip(tooltip);
			};

		if (offers.reuse)
		{
			every("Reuse U-Net deep layers", "DeepReuse", Plugin::options.deepReuse,
				"Runs U-Net layers 2-6 once every N evaluations per frame position, the saved output in between.");

			every("Reuse coarse flow net", "CoarseReuse", Plugin::options.coarseReuse,
				"The coarse flow net runs in full on 1 of every N real frames (its head every time).");
			every("Reuse refinement flow net", "RefineReuse", Plugin::options.refineReuse,
				"The refinement flow net's deep layers run on 1 of every N real frames. Watch fast moving edges.");

			float motion = Plugin::options.reuseMotion;
			if (api->SliderFloat("Anti-ghosting on camera turns", &motion, 0.0f, 0.03f,
				motion <= 0.0f ? "off" : "%.3f (lower = safer)"))
			{
				Plugin::options.reuseMotion = std::clamp(motion, 0.0f, 0.05f);
				api->SetFloat(self, "ReuseTurnStep", Plugin::options.reuseMotion);
			}
			api->ItemTooltip("With Reuse on: each time the camera's turning changes by this much, reuse drops one step,\n"
							 "and climbs back once the turn is steady. Lower = safer, higher = saves more. 0 = off.");

			bool stagger = Plugin::options.reuseStagger;
			if (api->Checkbox("Stagger reuse full runs", &stagger))
				setStagger(stagger);
			api->ItemTooltip("With Reuse on: each reused part runs in full on a different real frame, so frame times stay\n"
							 "even. Same savings on average.");
		}

		if (offers.unetScale)
		{
			const char* const scaleItems[] = { "Full (as Intel's)", "3/4", "1/2" };
			int32_t scale = std::clamp(Plugin::options.unetScale.load(), 0, 2);
			const bool scaleDisabled[] = { false, false, false };
			if (api->Combo("U-Net resolution", &scale, scaleItems, 3, scaleDisabled))
			{
				Plugin::options.unetScale = scale;
				api->SetInt(self, "UNetScale", scale);
			}
			api->ItemTooltip("XeFG's blending network (its biggest cost) at 3/4 or 1/2 size per axis: faster, softer edges on\n"
							 "moving things, UI text can flicker without HUDless. Int8 dot products mode only.");

			bool sideHalf = Plugin::options.unetSideHalf;
			if (api->Checkbox("Side frames' U-Net at 1/2 (3X and up)", &sideHalf))
				setSideHalf(sideHalf);
			api->ItemTooltip("3X: the 2nd generated frame, 4X and up: the frames away from the middle run the U-Net at 1/2,\n"
							 "the rest at the resolution above. UI text can flicker on them without HUDless. Int8 dot\n"
							 "products mode only.");
		}

		// The original's "Half-res MVs and depth" (key HalfInputs), moved here, and with an upscaler 80 % instead of
		// nothing (FrameGenerator::CaptureHalf). Where it can't apply nothing is reduced whatever the setting says
		const bool halfUsable = Plugin::halfInputsUsable;
		bool halfInputs = halfUsable && Plugin::options.halfInputs;
		api->Disabled(!halfUsable);
		if (api->Checkbox("Reduced MVs and depth", &halfInputs))
		{
			Plugin::options.halfInputs = halfInputs;
			api->SetBool(self, "HalfInputs", halfInputs);
		}
		api->ItemTooltip("Smaller motion vectors and depth for XeFG: half size at native or native AA, 80 % with an\n"
						 "upscaler. Edges of moving objects become less defined.");
		api->Disabled(false);

		api->Section("Speed-ups (preserve image quality)");

		// On: mode 2 (2X, and a pair's first generated frame at 3X and up), off: 0. Mode 1 (2X only) is left to the
		// variable and the ini
		bool direct = Plugin::options.directOutput != 0;
		if (api->Checkbox("Direct output", &direct))
		{
			Plugin::options.directOutput = direct ? 2 : 0;
			api->SetInt(self, "DirectOutput", Plugin::options.directOutput);
		}
		api->ItemTooltip("XeFG writes the first generated frame of each pair straight to the game's output. Same image.");

		bool mfgCopies = Plugin::options.mfgCopies;
		if (api->Checkbox("Optimize MFG copies", &mfgCopies))
			setMfgCopies(mfgCopies);
		api->ItemTooltip("3X and up: fewer copies for the capture and the later generated frames. Same image.");

		if (offers.ownPasses)
		{
			bool optical = Plugin::options.opticalCompose;
			if (api->Checkbox("Optical warp in composition", &optical))
				setOptical(optical);
			api->ItemTooltip("The final pass works two of the moved colors out again instead of reading them from memory, which saves\n"
							 "memory traffic. Any resolution, 8 or 10-bit output. On DX12 it also needs Rewritten warp. Not for the\n"
							 "XMX network.\n"
							 "Uses the original passes while profiling or when inputs do not match.");
			if (optical)
				api->Text(Plugin::options.opticalActive ? "Last composition: active" : "Last composition: original or pending");

			bool fastWarp = Plugin::options.fastWarp;
			if (api->Checkbox("Rewritten warp", &fastWarp))
				setFastWarp(fastWarp);
			api->ItemTooltip("XeFG's warp, its heaviest pass after the U-Net, written again with about half the math and fewer\n"
							 "reads. Same image. With Optical warp in composition it also stops storing its images, and\n"
							 "blends their colors without rounding them to 10 bits first: some pixels change by 1/1023,\n"
							 "towards the exact color, and a few on hard edges by up to 4/1023. On DX12 it needs Optical warp\n"
							 "in composition. Not for the XMX network.");
			if (fastWarp)
			{
				const int32_t active = Plugin::options.fastWarpActive;
				api->Text(active == 2 ? "Last warp: rewritten, nothing stored" : active ? "Last warp: rewritten"
					: "Last warp: XeFG's or pending");
			}
		}

		// The options that this driver leaves without shaders aren't there (NetworkPort::OwnPassesFailed), which is said instead of keeping quiet
		std::string missing;
		for (const auto& [failed, name] : { std::pair{ &offers.warpsFailed, "Optical warp in composition, Rewritten warp" },
			std::pair{ &offers.splatFailed, "Faster splat" }, std::pair{ &offers.cleanUiFailed, "Cleaner UI" },
			std::pair{ &offers.sharperFailed, "both warps with Sharper motion on" },
			std::pair{ &offers.sharperHudlessFailed, "both warps with Sharper motion on and UI interpolation off" },
			std::pair{ &offers.plainFailed, "both warps with Sharper motion off" },
			std::pair{ &offers.plainHudlessFailed, "both warps with Sharper motion and UI interpolation off" },
			std::pair{ &offers.sharpPassFailed, "Sharper motion without Optical warp in composition" },
			std::pair{ &offers.networksFailed, "Faster networks" }, std::pair{ &offers.portFailed, "the network port" } })
			if (*failed)
				missing += (missing.empty() ? "" : ", ") + std::string(name);
		if (!missing.empty())
			api->Text(("Not available, their shaders can't be created here (more in the log):\n" + missing).c_str());

		if (offers.fastNetworks)
		{
			bool fastNetworks = Plugin::options.fastNetworks;
			if (api->Checkbox("Faster networks", &fastNetworks))
				setFastNetworks(fastNetworks);
			api->ItemTooltip("Parts of XeFG's networks written again for RDNA 2, with fewer instructions and reads. Same image.\n"
							 "Int8 dot products in waves of 32, which is what RDNA 2 gets, on Vulkan and D3D12. On Vulkan it\n"
							 "saves more: some of the kernels are made with the network's weights once the game runs.\n"
							 "Every other mode has kernels of its own.");
		}

		if (offers.skipWaits)
		{
			bool skipWaits = Plugin::options.skipWaits;
			if (api->Checkbox("Skip unneeded waits", &skipWaits))
				setSkipWaits(skipWaits);
			api->ItemTooltip("Passes that have nothing to do with each other run at the same time instead of one after the\n"
							 "other. Same passes, same image. Vulkan.");
		}

		if (offers.columnSplat)
		{
			bool columnSplat = Plugin::options.columnSplat;
			if (api->Checkbox("Faster splat", &columnSplat))
				setColumnSplat(columnSplat);
			api->ItemTooltip("XeFG moves every motion vector to where it lands in the generated frame. This does it with half the\n"
							 "writes, so it saves the most while things move. Same image. Needs Optical warp in composition and\n"
							 "Rewritten warp, and a game with inverted depth and motion vectors smaller than the output.");
			if (columnSplat)
				api->Text(Plugin::options.columnSplatActive ? "Last splat: ours" : "Last splat: XeFG's or pending");
		}
	}

	// valarck: the diagnostic tools in a section of their own below Speed-ups, "Debug lines" of the original's Settings with them. None of them is saved
	void DrawDebug()
	{
		api->Section("Debug");

		bool debugLines = Plugin::options.debugLines;
		if (api->Checkbox("Debug lines", &debugLines))
			Plugin::options.debugLines = debugLines;
		api->ItemTooltip("XeFG draws debug lines into the frames it generated. Not saved.");

		bool profile = Plugin::options.profile;
		if (api->Checkbox("Per-dispatch profile (log)", &profile))
			Plugin::options.profile = profile;
		api->ItemTooltip("Writes the GPU time of every XeFG dispatch to the log every 10 s. Costs ~40 us per\n"
						 "dispatch while on, so the times above go up. Not saved.");

		bool dump = Plugin::options.dumpShaders;
		if (api->Checkbox("Dump XeFG shaders", &dump))
			Plugin::options.dumpShaders = dump;
		api->ItemTooltip("Saves the shaders XeFG creates from now on to xefg_shaders next to the dll\n"
						 "(they're created when XeFG's context is, e.g. after changing Wave matrices). Not saved.");

		const auto measure = Timing::MeasureState();
		if (measure.running)
		{
			if (api->Button("Stop measuring"))
				Timing::StopMeasure();
			api->Text(std::format("Measuring, {} %: close the menu and keep playing", measure.percent).c_str());
		}
		else
		{
			if (api->Button("Measure and save frames (about 2 minutes)"))
				Timing::StartMeasure();
			api->ItemTooltip("Close the menu and keep moving around until it ends. It turns each speed-up off and on by itself to\n"
							 "measure what it saves, and saves some real frames, with what XeFG makes the others from. Everything\n"
							 "goes to the xefg_data folder next to the dll (about 200 MB). Your settings come back at the end.\n"
							 "Stop measuring keeps what it has measured until then.\n"
							 "Frames are only saved on Vulkan.");
			if (measure.done)
				Green("Done: it's in the xefg_data folder next to the dll");
		}
	}

	void DrawTab(void*)
	{
		DrawStatus();
		DrawSettings();
		DrawSpeedups();
		DrawDebug();
	}
} // namespace

void Plugin::Report(const Status& reported)
{
	std::scoped_lock lock(mutex);
	status = reported;
	reportedAt = GetTickCount64();
}

void Plugin::LogOptions(uint32_t generatedFrames)
{
	const auto& o = Plugin::options;
	const std::pair<const char*, int32_t> now[] = { { "generated frames", int32_t(generatedFrames) }, { "XMX network", o.xmxNetwork },
		{ "wave matrices", int32_t(o.waveMatrices.load()) }, { "network port", o.networkPort }, { "UI interpolation", o.uiInterpolation },
		{ "sharper motion", o.sharpBlend }, { "cleaner UI", o.cleanUi }, { "direct output", o.directOutput }, { "MFG copies", o.mfgCopies },
		{ "optical warp", o.opticalCompose }, { "rewritten warp", o.fastWarp }, { "faster networks", o.fastNetworks }, { "skip waits", o.skipWaits },
		{ "faster splat", o.columnSplat }, { "shared flows", o.shareFlows }, { "reuse deep", o.deepReuse }, { "coarse", o.coarseReuse },
		{ "refinement", o.refineReuse }, { "staggered", o.reuseStagger }, { "U-Net scale", o.unetScale }, { "side frames at 1/2", o.unetSideHalf },
		{ "reduced inputs", o.halfInputs }, { "debug lines", o.debugLines } };
	static int32_t logged[std::size(now)];
	static uint64_t at = 0;
	// Not every time where they change all the time: by a game that picks the frames as it goes, or by Measure
	if (std::ranges::equal(now, logged, {}, [](const auto& option) { return option.second; }) || (at && GetTickCount64() - at < 5000) ||
		Timing::MeasureState().running)
		return;
	std::string text;
	for (size_t i = 0; i < std::size(now); i++)
	{
		text += std::format("{}{} {}", i ? ", " : "", now[i].first, now[i].second);
		logged[i] = now[i].second;
	}
	at = GetTickCount64();
	Log::Info("Options: {}", text);
}

void Plugin::CleanUiPair(bool remembered)
{
	constexpr uint32_t Many = 30;
	static uint32_t without = 0, times = 0;
	if (!remembered && ++without == Many && times < 10)
		Log::Warn("Cleaner UI: it started from nothing in {} pairs of real frames in a row, so it does little", Many);
	else if (remembered && without >= Many && times++ < 10)
		Log::Info("Cleaner UI: it goes on from pair to pair again, after {}", without);
	if (remembered)
		without = 0;
}

extern "C" __declspec(dllexport) bool OptiPluginInit(const OptiPluginApi* optiApi, OptiPlugin* plugin)
{
	api = optiApi;
	self = plugin;

	Log::Info("OptiScaler plugin API version {}", api->version);
	// valarck: which build a log is from. Goes up with every release, together with CHANGELOG.md
	Log::Info("dlssg-to-xefg (Valarck) build {}", 77);

	Plugin::options.xmxNetwork = api->GetBool(self, "XmxNetwork", Plugin::options.xmxNetwork);
	Plugin::options.uiInterpolation = api->GetBool(self, "UiInterpolation", Plugin::options.uiInterpolation);
	Plugin::options.networkPort = api->GetBool(self, "NetworkPort", Plugin::options.networkPort);
	Plugin::options.shareFlows = api->GetBool(self, "ShareFlows", Plugin::options.shareFlows);
	Plugin::options.halfInputs = api->GetBool(self, "HalfInputs", Plugin::options.halfInputs);
	Plugin::options.sharpBlend = api->GetBool(self, "SharpBlend", Plugin::options.sharpBlend);
	Plugin::options.vkd3dVulkan = api->GetBool(self, "Vkd3dVulkan", Plugin::options.vkd3dVulkan);
	Plugin::options.deepReuse = std::clamp(api->GetInt(self, "DeepReuse", Plugin::options.deepReuse), 1, 6);
	Plugin::options.coarseReuse = std::clamp(api->GetInt(self, "CoarseReuse", Plugin::options.coarseReuse), 1, 6);
	Plugin::options.refineReuse = std::clamp(api->GetInt(self, "RefineReuse", Plugin::options.refineReuse), 1, 6);
	Plugin::options.reuseMotion = std::clamp(api->GetFloat(self, "ReuseTurnStep", Plugin::options.reuseMotion), 0.0f,
		0.05f);
	Plugin::options.directOutput = std::clamp(api->GetInt(self, "DirectOutput", Plugin::options.directOutput), 0, 2);
	Plugin::options.unetScale = std::clamp(api->GetInt(self, "UNetScale", Plugin::options.unetScale), 0, 2);
	// Wmma=false is the older AMD WMMA checkbox, off
	const auto waveMatrices = api->GetInt(self, "WaveMatrices", api->GetBool(self, "Wmma", true)
		? (int32_t)Plugin::WaveMatrices::Auto : (int32_t)Plugin::WaveMatrices::Off);
	if (waveMatrices >= (int32_t)Plugin::WaveMatrices::Off && waveMatrices <= (int32_t)Plugin::WaveMatrices::DotProduct)
		Plugin::options.waveMatrices = static_cast<Plugin::WaveMatrices>(waveMatrices);

	Plugin::options.mfgCopies = api->GetBool(self, "MfgCopies", Plugin::options.mfgCopies);
	Plugin::options.reuseStagger = api->GetBool(self, "ReuseStagger", Plugin::options.reuseStagger);
	Plugin::options.unetSideHalf = api->GetBool(self, "UNetSideHalf", Plugin::options.unetSideHalf);
	Plugin::options.opticalCompose = api->GetBool(self, "OpticalCompose", false);
	Plugin::options.fastWarp = api->GetBool(self, "Rdna2Warp", false);
	Plugin::options.fastNetworks = api->GetBool(self, "FastNetworks", false);
	Plugin::options.skipWaits = api->GetBool(self, "SkipWaits", false);
	Plugin::options.columnSplat = api->GetBool(self, "ColumnSplat", false);
	Plugin::options.cleanUi = api->GetBool(self, "CleanUi", false);
	return api->RegisterTab(self, "dlssg-to-xefg (Valarck)", "XeFG replacing DLSS Frame Generation", DrawTab, nullptr);
}
