#include "Plugin.h"
#include "TunedVersion.h"
#include "Log.h"
#include "NetworkPort.h"
#include "Timing.h"
#include "Util.h"
#include "XeFG.h"
#include "XeFGModel16.h"
#include "XeFGModels.h"
#include "optiscaler_plugin.h"

#include <psapi.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <string_view>
#include <iterator>
#include <mutex>
#include <span>
#include <string>
#include <utility>

namespace
{
	const OptiPluginApi* api = nullptr;
	OptiPlugin* self = nullptr;

	std::mutex mutex;
	Plugin::Status status;
	std::string mods; // FindMods
	ULONGLONG reportedAt = 0;

	// No real frame for this long and frame generation is off
	constexpr ULONGLONG IdleAfterMs = 1000;

	void SetModel(int32_t model)
	{
		if (model == 0 || XeFGModels::Get(model).id == model)
			Plugin::options.model = model;
	}

	// "17, XMX"
	std::string ModelName(int32_t id)
	{
		const auto& model = XeFGModels::Get(id);
		return std::format("{}, {}", model.id, Plugin::hasXmx ? model.name : model.nameNoXmx);
	}

	// The tab's variants, besides Auto
	constexpr const char* StockName = "Stock";
	constexpr const char* DotName = "DP4a (AMD)";
	constexpr const char* WmmaName = "WMMA (AMD)";
	constexpr const char* CoopName = "Coop matrix"; // in WMMA's place on Vulkan
	constexpr const char* CudaName = "Cuda (Nvidia)";
	constexpr const char* LinAlgName = "LinAlg (SM 6.10)";

	const char* VariantName(WaveMatrix::Path path)
	{
		switch (path)
		{
		case WaveMatrix::Path::DotProduct: return DotName;
		case WaveMatrix::Path::AmdIntrinsics: return WmmaName;
		case WaveMatrix::Path::CooperativeMatrix: return CoopName;
		case WaveMatrix::Path::Cuda: return CudaName;
		case WaveMatrix::Path::LinAlg: return LinAlgName;
		default: return StockName;
		}
	}

	void SetXmxUploads(int32_t mode)
	{
		if (mode >= 0 && mode <= 3)
			Plugin::options.xmxUploads = mode;
	}

	void SetReuseMotion(float step)
	{
		if (std::isfinite(step))
			Plugin::options.reuseMotion = std::clamp(step, 0.0f, 0.05f);
	}

	// DLSSG_TO_XEFG_SHARE_FLOWS, DLSSG_TO_XEFG_HALF_INPUTS, DLSSG_TO_XEFG_SHARP and DLSSG_TO_XEFG_CM_FLOWS, 0 or 1, set
	// the tab's switches (and the ini's CmFlows) before OptiScaler's settings are read, for runs without the menu.
	// DLSSG_TO_XEFG_MODEL, 0 (Auto) or 15 to 18, is the tab's Model.
	// DLSSG_TO_XEFG_XMX_UPLOADS, 0 to 3, and DLSSG_TO_XEFG_XMX_TIME_TEST, 0 or 1, are the ini's XmxUploads and XmxTimeTest
	const bool environmentRead = []
		{
			char setting[32]{};
			// Not one that doesn't fit, which leaves nothing in setting
			const auto given = [&](const char* name)
				{
					const DWORD length = GetEnvironmentVariableA(name, setting, sizeof(setting));
					return length && length < sizeof(setting);
				};
			if (given("DLSSG_TO_XEFG_SHARE_FLOWS"))
				Plugin::options.shareFlows = setting[0] != '0';
			if (given("DLSSG_TO_XEFG_HALF_INPUTS"))
				Plugin::options.halfInputs = setting[0] != '0';

			// The speed-ups' variables, the same way
			const auto every = [&](const char* name, std::atomic<int32_t>& option)
				{
					if (given(name))
						option = std::clamp(atoi(setting), 1, 6);
				};
			every("DLSSG_TO_XEFG_DEEP_REUSE", Plugin::options.deepReuse);
			every("DLSSG_TO_XEFG_COARSE_REUSE", Plugin::options.coarseReuse);
			every("DLSSG_TO_XEFG_REFINE_REUSE", Plugin::options.refineReuse);
			if (given("DLSSG_TO_XEFG_REUSE_MOTION"))
				SetReuseMotion(float(atof(setting)));
			if (given("DLSSG_TO_XEFG_DIRECT_OUTPUT"))
				Plugin::options.directOutput = setting[0] == '0' ? 0 : setting[0] == '1' ? 1 : 2;
			if (given("DLSSG_TO_XEFG_PROFILE"))
				Plugin::options.profile = setting[0] == '1';
			// 75 or 3/4, 50 or 1/2; anything else full
			if (given("DLSSG_TO_XEFG_UNET_SCALE"))
			{
				const std::string_view value = setting;
				Plugin::options.unetScale = value == "75" || value == "3/4" ? 1 : value == "50" || value == "1/2" ? 2 : 0;
			}
			// 0 or 1
			if (given("DLSSG_TO_XEFG_REUSE_STAGGER"))
				Plugin::options.reuseStagger = setting[0] == '1';
			// 0 or 1
			if (given("DLSSG_TO_XEFG_UNET_SIDE_HALF"))
				Plugin::options.unetSideHalf = setting[0] == '1';
			if (given("DLSSG_TO_XEFG_SHARP"))
				Plugin::options.sharpBlend = setting[0] != '0';
			if (given("DLSSG_TO_XEFG_CM_FLOWS"))
				Plugin::options.cmFlows = setting[0] != '0';
			if (given("DLSSG_TO_XEFG_MODEL"))
				SetModel(atoi(setting));
			if (given("DLSSG_TO_XEFG_XMX_UPLOADS"))
				SetXmxUploads(setting[0] - '0');
			if (given("DLSSG_TO_XEFG_XMX_TIME_TEST"))
				Plugin::options.xmxTimeTest = setting[0] != '0';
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
		api->TextDisabled(VLCK_NAME " \xC2\xB7 " VLCK_DATE " \xC2\xB7 " VLCK_COMMIT);

		if (state == XeFG::LoadState::Failed)
		{
			Red("No compatible libxess_fg.dll");
			logTooltip();
		}
		else if (active && current.failed)
		{
			Red("XeFG couldn't start");
			logTooltip();
		}
		else if (active)
		{
			Green(std::format("Generating {}x", current.generatedFrames + 1).c_str());
			api->Text(std::format("{}x{} \xC2\xB7 {}{}", current.width, current.height,
				current.hudless ? "HUDless UI" : "UI interpolated", current.hdr16 ? " \xC2\xB7 16-bit HDR" : "").c_str());

			if (current.hdr16)
			{
				api->ItemTooltip("XeFG gets 16-bit HDR as HDR10 and its frames are converted back.\n"
								 "Real frames stay as the game made them.");
			}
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
			const auto& model = XeFGModels::Get(current.model);
			line += std::format(" \xC2\xB7 model {}", ModelName(model.id));

			if (model.ownKernels)
			{
				line += std::format(" \xC2\xB7 {}", VariantName(current.waveMatrix));
				// XeFG's own shaders run the other parts, all of them until the kernels are compiled
				if (const uint32_t ported = NetworkPort::PortedParts();
					current.waveMatrix != WaveMatrix::Path::None && ported < NetworkPort::Parts)
					line += std::format(" ({} of {} parts)", ported, NetworkPort::Parts);
			}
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
			api->Text(std::format("Variant: preparing kernels {}/{}", progress.done, progress.total).c_str());
			api->ItemTooltip("Generated frames use XeFG's own shaders until the variant's kernels are compiled");
		}
	}

	// The two options that Cleaner UI goes in: its checkbox is enough
	void TurnOnForCleanUi()
	{
		if (!Plugin::options.opticalCompose)
			Plugin::options.opticalCompose = true, api->SetBool(self, "OpticalCompose", true);
		if (!Plugin::options.fastWarp)
			Plugin::options.fastWarp = true, api->SetBool(self, "Rdna2Warp", true);
	}

	// What Cleaner UI goes by, for the menu
	std::string CleanUiSource(int32_t active)
	{
		const std::string name = Plugin::HudlessName();
		const bool matched = Plugin::hudlessColors == Plugin::HudlessColors::Matched;
		if (active == 2)
			return "Using " + name + (matched ? ", with its colors adapted to the frame's" : "");
		if (active == 3)
			return Plugin::hudlessNvngx && Plugin::hudlessSame ? name + " is the same as the frame, nothing to clean" : "Checking " + name + ", move the camera";
		if (active == 4)
			return !Plugin::hudlessProvided ? "Waiting for " + name : matched || Plugin::hudlessShare < 0 ? "Checking " + name :
				name + (Plugin::hudlessLacks ? " lacks a part of the scene" : Plugin::hudlessOther ? " is another frame's" : " looks wrong") +
				", nothing is cleaned";
		if (!Plugin::hudlessProvided)
			return std::string("No HUDless, using UI detection") + (Plugin::optiInput == Plugin::HudlessFrom::HudFix ? ". Try with HUDFix on" : "");
		if (matched)
			return "Checking " + name + " with its colors adapted, move the camera";
		// OptiScaler's setting is how late HUDfix takes the image: too late, and the game has already drawn the UI
		const bool hudFix = Plugin::hudlessFrom == Plugin::HudlessFrom::HudFix;
		if (Plugin::hudlessLacks)
			return name + " lacks a part of the scene, using UI detection" + (hudFix ? ". Try a higher HUDFix Limit" : "");
		if (Plugin::hudlessShare == 0)
			return name + " has the UI in it, using UI detection" + (hudFix ? ". Try a lower HUDFix Limit" : "");
		if (Plugin::hudlessOther)
			return name + " is another frame's, using UI detection" + (hudFix ? ". Try without Use Game's Reflex Markers" : "");
		return name + " looks wrong, using UI detection" + (hudFix ? ". Try another HUDFix Limit" : "");
	}

	void DrawSettings()
	{
		const auto& offers = Plugin::offers;
		api->Section("Settings");

		// The network that ran last, the settings that aren't for it are grayed
		int32_t running;
		{
			std::scoped_lock lock(mutex);
			running = status.model;
		}
		const auto& model = XeFGModels::Get(running);
		const std::string notForModel = std::format("Not for model {}", ModelName(model.id));

		// OptiScaler's Disabled is one switch, not a stack: every block that sets it ends it before the next one
		if (Plugin::intel || Plugin::model16)
		{
			// Other GPUs than Intel's never run the CM ones and only see this with the file for 16
			static constexpr int32_t Intels[] = { 0, XeFGModels::Cm, XeFGModels::CmMultiFrame, XeFGModels::Hlsl,
				XeFGModels::HlslMultiFrame };
			static constexpr int32_t Others[] = { 0, XeFGModels::Hlsl, XeFGModels::HlslMultiFrame };
			const std::span<const int32_t> models = Plugin::intel ? std::span<const int32_t>(Intels) : Others;
			std::string names[std::size(Intels)];
			const char* items[std::size(Intels)];
			bool disabled[std::size(Intels)]{};
			int32_t item = 0;

			for (size_t i = 0; i < models.size(); i++)
			{
				const int32_t id = models[i];
				names[i] = id ? ModelName(id) : "Auto";
				items[i] = names[i].c_str();
				disabled[i] = id && (Plugin::ModelFailed(id) || (XeFGModels::Get(id).cm && !Plugin::cmModels) ||
					(id == XeFGModels::HlslMultiFrame && !Plugin::model16));
				if (id == Plugin::options.model)
					item = int32_t(i);
			}

			if (api->Combo("Model", &item, items, int32_t(models.size()), disabled))
			{
				Plugin::options.model = models[item];
				api->SetInt(self, "Model", models[item]);
				// The older checkbox, off means 18 where Model is Auto
				if (!api->GetBool(self, "XmxNetwork", true))
					api->SetBool(self, "XmxNetwork", true);
			}

			const bool xmx = Plugin::hasXmx;
			std::string tooltip = !Plugin::intel
				? "Which of XeFG's networks runs.\n"
				  "18: the default one, with all the speedups below.\n"
				: std::format("Which of XeFG's networks runs, 17 and 15 on {} (DX12 only).\n"
				  "17: the network every GPU can run as 18.\n"
				  "15: made for several fake frames per real one.\n",
				  xmx ? "the GPU's XMX units" : "Intel's own kernels");
			tooltip += Plugin::intel ? "16: the same as 15 for any GPU, without the speedups below.\n"
				: "16: made for several fake frames per real one, without the speedups below.\n";
			if (!Plugin::model16)
				tooltip += XeFGModel16::Available()
					? "It needs a file of Intel's that isn't here: igxess_fg.dll from Intel's driver 101.8531 or 101.8626, no\n"
					  "other version has it. It's in the Graphics folder of the extracted driver installer. Put it next to\n"
					  "this dll and restart the game, the log says what's wrong with one that is there.\n"
					: "It can't run with this libxess_fg.dll, or couldn't start.\n";
			tooltip += !Plugin::intel ? "Auto: 18.\n" : xmx ? "Auto: 17, or 18 where 17 can't run.\n"
				: "Auto: 17 where it runs, else 18 at 2x and 16 at 3x and up, a few seconds after the multiplier changed.\n";
			tooltip += "Changing it recreates XeFG's context at once. The grayed ones can't run here or couldn't start, see\n"
				"the log.";
			api->ItemTooltip(tooltip.c_str());
		}

		// Vulkan has cooperative matrices in place of D3D12's AMD intrinsics, and no LinAlg
		using Plugin::WaveMatrices;
		const bool vulkan = Plugin::vulkan;
		const bool noWmma = vulkan ? Plugin::cooperativeMatrices != Plugin::Xmx::Supported
			: Plugin::amdIntrinsics == Plugin::Xmx::Unsupported;
		const bool noLinAlg = vulkan || Plugin::linAlg == Plugin::Xmx::Unsupported;
		const bool noDot = Plugin::dotProducts != Plugin::Xmx::Supported;
		const bool noCuda = Plugin::cuda != Plugin::Xmx::Supported;
		const bool none = noWmma && noLinAlg && noDot && noCuda;

		const char* const items[] = { StockName, "Auto", DotName, vulkan ? CoopName : WmmaName, CudaName, LinAlgName };
		const WaveMatrices values[] = { WaveMatrices::Off, WaveMatrices::Auto, WaveMatrices::DotProduct,
			vulkan ? WaveMatrices::CooperativeMatrix : WaveMatrices::AmdIntrinsics, WaveMatrices::Cuda, WaveMatrices::LinAlg };
		const bool disabled[] = { false, none, noDot, noWmma, noCuda, noLinAlg };
		auto item = int32_t(std::ranges::find(values, Plugin::ForApi(Plugin::options.waveMatrices, vulkan)) - values);

		api->Disabled(none);

		// Not saved: every start is in Auto
		if (api->Combo("Variant", &item, items, int32_t(std::size(items)), disabled))
			Plugin::options.waveMatrices = values[item];

		api->ItemTooltip(!model.ownKernels ? notForModel.c_str() : none
			? "This GPU or driver can't run any of dlssg-to-xefg's own kernels, so XeFG's shaders run"
			: vulkan
			? "Which kernels run the network, same output with all of them. The grayed ones can't run here.\n"
			  "Stock: XeFG's own shaders.\n"
			  "Auto: Cuda on Nvidia RTX, DP4a on RDNA2, Coop matrix on RDNA3 and RDNA4.\n"
			  "DP4a: INT8 dot products.\n"
			  "Coop matrix: INT8 matrices, needs VK_EXT_cooperative_matrix_maintenance1.\n"
			  "Cuda: the tensor cores of Nvidia RTX GPUs, any driver.\n"
			  "LinAlg: DX12 only.\n"
			  "Every start of the game is in Auto, another pick lasts until it's closed.\n"
			  "Changing it recreates XeFG's context."
			: "Which kernels run the network, same output with all of them. The grayed ones can't run here.\n"
			  "Stock: XeFG's own shaders.\n"
			  "Auto: Cuda on Nvidia RTX, DP4a on RDNA2, WMMA on RDNA3 and RDNA4, else LinAlg.\n"
			  "DP4a: INT8 dot products.\n"
			  "WMMA: INT8 matrices.\n"
			  "Cuda: the tensor cores of Nvidia RTX GPUs, any driver.\n"
			  "LinAlg: INT8 matrices on any GPU that has them, DX12 only. Needs the 1.621 Agility SDK\n"
			  "(OptiScaler's FsrAgilitySDKUpgrade).\n"
			  "Every start of the game is in Auto, another pick lasts until it's closed.\n"
			  "Changing it recreates XeFG's context.");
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

			api->ItemTooltip("XeFG runs on the Vulkan device behind vkd3d-proton's D3D12. Off runs it on vkd3d-proton's\n"
							 "D3D12. Same output, Variant above offers what the picked one has.\n"
							 "Recreates XeFG's context.");
		}

		bool shareFlows = Plugin::options.shareFlows;
		api->Disabled(!model.scaledFlows);

		if (api->Checkbox("Share flow nets between fake frames", &shareFlows))
		{
			Plugin::options.shareFlows = shareFlows;
			api->SetBool(self, "ShareFlows", shareFlows);
		}

		api->ItemTooltip(!model.scaledFlows ? notForModel.c_str()
			: model.cm ? "Improves performance at 3x and 4x, same image. Always active in 5x, 6x and constant fps mode."
			: "Improves performance at 3x and 4x but may introduce artifacting with objects that left\n"
			  "the screen between the two frames. Always active in 5x, 6x and constant fps mode.");
		api->Disabled(false);

		// valarck: "Half-res MVs and depth" is in the Speed-ups section

		// Measure turns this one, Cleaner UI and the speed-ups off and on by itself, and puts back at its end what they were at its start
		const bool measuring = Timing::MeasureState().running;

		if (offers.defaultNetwork)
		{
			bool sharpBlend = Plugin::options.sharpBlend;
			api->Disabled(measuring);

			if (api->Checkbox("Sharper motion", &sharpBlend))
			{
				Plugin::options.sharpBlend = sharpBlend;
				api->SetBool(self, "SharpBlend", sharpBlend);
			}

			api->ItemTooltip("Keeps the detail of moving textures, such as a road at speed, that XeFG blurs. Changes the image,\n"
							 "and makes every generated frame cost more. Costs the least with Optical warp in composition and\n"
							 "Rewritten warp on, with UI interpolation on or off. Only for model 18.");
			api->Disabled(false);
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
			api->Disabled(!uiInterpolation || measuring);

			if (api->Checkbox("Cleaner UI", &cleanUi))
			{
				Plugin::options.cleanUi = cleanUi;
				api->SetBool(self, "CleanUi", cleanUi);
				if (cleanUi)
					TurnOnForCleanUi();
			}

			api->ItemTooltip(!uiInterpolation
				? "Not needed: with UI interpolation off the UI isn't moved with the scene, so it leaves no copies to clean."
				: "Removes the faint copies that the game's UI (crosshair, map, texts) leaves beside it while the camera\n"
							 "moves, and keeps it sharper. The UI stays as smooth as the scene. It knows the UI by the game's HUDless\n"
							 "image. Where there's none, or one that isn't from nvngx isn't usable, it finds the UI on its own.\n"
							 "Changes the image and adds a small pass per real frame. Turns on Optical warp in composition and\n"
							 "Rewritten warp, which it needs. Only for model 18.");
			api->Disabled(false);
			if (!uiInterpolation)
				api->TextDisabled("Not needed: UI interpolation is off");
			else if (cleanUi)
			{
				const int32_t active = Plugin::options.cleanUiActive;
				api->Text(active && active < 3 ? "Last generated frame: UI cleaned" : "Last generated frame: UI not cleaned, or pending");
				if (active)
					api->TextDisabled(CleanUiSource(active).c_str());
				if (const auto mods = active ? Plugin::HudlessMods() : std::string(); !mods.empty())
					api->TextColored(1.0f, 0.85f, 0.2f, 1.0f, ("Maybe because of " + mods).c_str());
			}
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
		if (Timing::MeasureState().running)
		{
			api->Section("Speed-ups");
			api->Text("Measuring: they can be changed again once it ends or is stopped");
			return;
		}

		api->Section("Speed-ups");

		// Defaults: every speed-up off, what the original dlssg-to-xefg does. It writes them all, since what isn't saved starts as
		// recommended (Plugin::Options). Recommended: only what preserves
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
				Plugin::options.cleanUiActive = 0;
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

		const auto setDriverOptimizes = [](bool enabled)
			{
				Plugin::options.driverOptimizes = enabled;
				api->SetBool(self, "DriverOptimizes", enabled);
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
			setColumnSplat(false);
		}
		api->ItemTooltip("Only the speed-ups that preserve image quality: Direct output, Optimize MFG copies, optical\n"
						 "warp in composition, rewritten warp, faster networks and skip unneeded waits.\n"
						 "Turns off the ones that may reduce it. It's how the plugin starts if nothing is saved.");
		api->SameLine();
		// The most saving of each option. The camera turn guard stays at its default: without it
		// reuses of 1 of every 6 doubled characters in fast turns
		if (api->Button("Apply maximum savings (lossy)"))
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
		api->ItemTooltip("Lossy: it reduces image quality.\n"
						 "Reuses 1 of every 6 (staggered), U-Net 1/2, Direct output, Optimize MFG copies, reduced MVs\n"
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
			setDriverOptimizes(false);
			Plugin::options.sharpBlend = false;
			api->SetBool(self, "SharpBlend", false);
			Plugin::options.cleanUi = false;
			api->SetBool(self, "CleanUi", false);
		}
		api->ItemTooltip("Everything as the original dlssg-to-xefg: every speed-up off. Save the settings to keep it so.");

		// The options that this driver leaves without shaders aren't there (NetworkPort::OwnPassesFailed), which is said instead of keeping quiet
		std::string missing;
		for (const auto& [failed, name] : { std::pair{ &offers.warpsFailed, "Optical warp in composition, Rewritten warp" },
			std::pair{ &offers.splatFailed, "Faster splat" }, std::pair{ &offers.cleanUiFailed, "Cleaner UI" },
			std::pair{ &offers.sharperFailed, "both warps with Sharper motion on" },
			std::pair{ &offers.sharperHudlessFailed, "both warps with Sharper motion on and UI interpolation off" },
			std::pair{ &offers.plainFailed, "both warps with Sharper motion off" },
			std::pair{ &offers.plainHudlessFailed, "both warps with Sharper motion and UI interpolation off" },
			std::pair{ &offers.sharpPassFailed, "Sharper motion without Optical warp in composition" },
			std::pair{ &offers.networksFailed, "Faster networks" }, std::pair{ &offers.portFailed, "the Variant's kernels" } })
			if (*failed)
				missing += (missing.empty() ? "" : ", ") + std::string(name);
		if (!missing.empty())
			api->Text(("Not available, their shaders can't be created here (more in the log):\n" + missing).c_str());

		if (offers.driverOptimizes)
		{
			bool driverOptimizes = Plugin::options.driverOptimizes;
			if (api->Checkbox("Keep driver optimization on", &driverOptimizes))
				setDriverOptimizes(driverOptimizes);
			api->ItemTooltip("NVIDIA's driver optimizes shaders again while they run, and stops when it thinks that the CPU has no\n"
							 "time for it. With this on it doesn't stop: for when the GPU time above stays higher than other times\n"
							 "with the same settings. It may take some minutes to go down, and does it by itself.\n"
							 "It's for the game's shaders too, and may cost some frame rate. Same image.");
		}

		// OptiScaler gives plugins nothing that folds. Hidden, every option stays as it is
		bool advanced = Plugin::options.advanced;
		if (api->Checkbox("Advanced", &advanced))
		{
			Plugin::options.advanced = advanced;
			api->SetBool(self, "Advanced", advanced);
		}
		api->ItemTooltip("Shows every speed-up on its own. The ones that are on stay on while they're hidden.");
		if (!advanced)
			return;

		api->Section("Speed-ups (may reduce image quality)");
		api->TextColored(1.0f, 0.85f, 0.2f, 1.0f, "Possible image quality loss, use at your own risk");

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
				SetReuseMotion(motion);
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
							 "moving things, UI text can flicker without HUDless. Only with the DP4a variant.");

			bool sideHalf = Plugin::options.unetSideHalf;
			if (api->Checkbox("Side frames' U-Net at 1/2 (3X and up)", &sideHalf))
				setSideHalf(sideHalf);
			api->ItemTooltip("3X: the 2nd generated frame, 4X and up: the frames away from the middle run the U-Net at 1/2,\n"
							 "the rest at the resolution above. UI text can flicker on them without HUDless. Only\n"
							 "with the DP4a variant.");
		}

		// The original's "Half-res MVs and depth" (key HalfInputs), moved here, and from 2x on 80 % instead of
		// nothing (FrameGenerator::CaptureHalf). Where it can't apply nothing is reduced whatever the setting says
		const bool halfUsable = Plugin::halfInputsUsable;
		bool halfInputs = halfUsable && Plugin::options.halfInputs;
		api->Disabled(!halfUsable);
		if (api->Checkbox("Reduced MVs and depth", &halfInputs))
		{
			Plugin::options.halfInputs = halfInputs;
			api->SetBool(self, "HalfInputs", halfInputs);
		}
		api->ItemTooltip("Smaller motion vectors and depth for XeFG: half the output's size where the game renders at up to\n"
						 "1.9x below it (native, native AA, Quality, Balanced), 80 % of the game's from Performance (2x) on.\n"
						 "Edges of moving objects become less defined.");
		api->Disabled(false);

		if (offers.columnSplat)
		{
			bool columnSplat = Plugin::options.columnSplat;
			if (api->Checkbox("Faster splat", &columnSplat))
				setColumnSplat(columnSplat);
			api->ItemTooltip("XeFG moves every motion vector to where it lands in the generated frame. This does it with half the\n"
							 "writes, so it saves the most while things move. Edges of moving objects become less defined, as\n"
							 "the splat that it takes the place of fills them in. Needs Optical warp in composition and Rewritten\n"
							 "warp, and a game with inverted depth and motion vectors smaller than the output.");
			if (columnSplat)
				api->Text(Plugin::options.columnSplatActive ? "Last splat: ours" : "Last splat: XeFG's or pending");
		}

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
			api->Disabled(Plugin::options.cleanUi && optical); // off, there would be no Cleaner UI either
			if (api->Checkbox("Optical warp in composition", &optical))
				setOptical(optical);
			api->Disabled(false);
			api->ItemTooltip("The final pass works two of the moved colors out again instead of reading them from memory, which saves\n"
							 "memory traffic. Any resolution, 8 or 10-bit output. On DX12 it also needs Rewritten warp. Only for\n"
							 "model 18.\n"
							 "Uses the original passes while profiling or when inputs do not match.");
			if (optical)
				api->Text(Plugin::options.opticalActive ? "Last composition: active" : "Last composition: original or pending");

			bool fastWarp = Plugin::options.fastWarp;
			api->Disabled(Plugin::options.cleanUi && fastWarp);
			if (api->Checkbox("Rewritten warp", &fastWarp))
				setFastWarp(fastWarp);
			api->Disabled(false);
			api->ItemTooltip("XeFG's warp, its heaviest pass after the U-Net, written again with about half the math and fewer\n"
							 "reads. Same image. With Optical warp in composition it also stops storing its images, and\n"
							 "blends their colors without rounding them to 10 bits first: some pixels change by 1/1023,\n"
							 "towards the exact color, and a few on hard edges by up to 4/1023. On DX12 it needs Optical warp\n"
							 "in composition. Only for model 18.");
			if (fastWarp)
			{
				const int32_t active = Plugin::options.fastWarpActive;
				api->Text(active == 2 ? "Last warp: rewritten, nothing stored" : active ? "Last warp: rewritten"
					: "Last warp: XeFG's or pending");
			}
		}

		if (offers.fastNetworks)
		{
			bool fastNetworks = Plugin::options.fastNetworks;
			if (api->Checkbox("Faster networks", &fastNetworks))
				setFastNetworks(fastNetworks);
			api->ItemTooltip("Parts of XeFG's networks written again for RDNA 2, with fewer instructions and reads. Same image.\n"
							 "DP4a in waves of 32, which is what RDNA 2 gets, on Vulkan and D3D12. On Vulkan it\n"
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
	}

	// valarck: the diagnostic tools in a section of their own below Speed-ups, "Debug lines" of the original's Settings with them. None of them is saved
	void DrawDebug()
	{
		api->Section("Debug");

		bool debugLines = Plugin::options.debugLines;
		if (api->Checkbox("Debug lines", &debugLines))
			Plugin::options.debugLines = debugLines;
		api->ItemTooltip("XeFG draws debug lines into the frames it generated. Not saved.");

		const auto measure = Timing::MeasureState();
		bool profile = Plugin::options.profile;
		api->Disabled(measure.running); // it's one of what Measure turns off and on
		if (api->Checkbox("Per-dispatch profile (log)", &profile))
			Plugin::options.profile = profile;
		api->ItemTooltip("Writes the GPU time of every XeFG dispatch to the log every 10 s. Costs ~40 us per\n"
						 "dispatch while on, so the times above go up. Not saved.");
		api->Disabled(false);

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
	const std::pair<const char*, int32_t> now[] = { { "generated frames", int32_t(generatedFrames) }, { "model", o.model },
		{ "variant", int32_t(o.waveMatrices.load()) }, { "UI interpolation", o.uiInterpolation },
		{ "sharper motion", o.sharpBlend }, { "cleaner UI", o.cleanUi }, { "direct output", o.directOutput }, { "MFG copies", o.mfgCopies },
		{ "optical warp", o.opticalCompose }, { "rewritten warp", o.fastWarp }, { "faster networks", o.fastNetworks }, { "skip waits", o.skipWaits },
		{ "faster splat", o.columnSplat }, { "shared flows", o.shareFlows }, { "reuse deep", o.deepReuse }, { "coarse", o.coarseReuse },
		{ "refinement", o.refineReuse }, { "staggered", o.reuseStagger }, { "U-Net scale", o.unetScale }, { "side frames at 1/2", o.unetSideHalf },
		{ "reduced inputs", o.halfInputs }, { "driver optimization kept on", o.driverOptimizes }, { "debug lines", o.debugLines } };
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

const char* Plugin::HudlessName()
{
	switch (hudlessFrom)
	{
	case HudlessFrom::Nvngx: return "HUDless from nvngx";
	case HudlessFrom::Streamline: return "HUDless from Streamline";
	case HudlessFrom::HudFix: return "HUDfix";
	case HudlessFrom::FsrFg: return "HUDless from FSR FG";
	case HudlessFrom::XeFg: return "HUDless from XeFG";
	default: return "HUDless";
	}
}

// Its version, as its menu has it, and the settings that say which frame an image without interface is of: for the logs that people send
static void LogOptiScaler(HMODULE module, const std::filesystem::path& ini)
{
	std::string version = "unknown";
	const auto found = FindResourceW(module, MAKEINTRESOURCEW(1), MAKEINTRESOURCEW(16)); // RT_VERSION
	const auto loaded = found ? LoadResource(module, found) : nullptr;
	if (const auto data = loaded ? static_cast<const wchar_t*>(LockResource(loaded)) : nullptr)
	{
		// A string's name, its end, up to a wchar_t so that the text starts at 4 bytes, and the text
		const std::wstring_view all(data, SizeofResource(module, found) / sizeof(wchar_t)), name(L"ProductVersion\0", 15);
		if (auto at = all.find(name); at != all.npos)
		{
			for (at += name.size(); at < all.size() && !all[at]; ++at);
			version.clear();
			for (; at < all.size() && all[at]; ++at)
				version += all[at] < 128 ? char(all[at]) : '?';
		}
	}
	const auto setting = [&](const wchar_t* section, const wchar_t* key)
	{
		char out[32]{};
		wchar_t value[32]{};
		GetPrivateProfileStringW(section, key, L"auto", value, DWORD(std::size(value)), ini.c_str());
		for (size_t i = 0; i + 1 < std::size(value) && value[i]; i++)
			out[i] = value[i] < 128 ? char(value[i]) : '?';
		return std::string(out);
	};
	Log::Info("OptiScaler {}, saved settings: FG input {}, output {}, HUDfix {}, limit {}, frames ahead {}, the game's Reflex markers {}", version,
		setting(L"FrameGen", L"FGInput"), setting(L"FrameGen", L"FGOutput"), setting(L"OptiFG", L"HUDFix"), setting(L"OptiFG", L"HUDLimit"),
		setting(L"FrameGen", L"AllowedFrameAhead"), setting(L"DLSSG", L"UseGamesReflexMarkers"));
}

// Which of OptiScaler's inputs its settings had when the game started, it doesn't change afterwards. Nothing else tells HUDfix's image from
// one that a game gives
static Plugin::HudlessFrom ReadOptiInput(const void* inOptiScaler)
{
	using From = Plugin::HudlessFrom;
	HMODULE module = nullptr;
	wchar_t path[MAX_PATH]{}, value[32]{};
	if (!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
		static_cast<const wchar_t*>(inOptiScaler), &module))
		return From::OptiScaler;
	if (const DWORD length = GetModuleFileNameW(module, path, MAX_PATH); !length || length >= MAX_PATH)
		return From::OptiScaler;
	const auto ini = std::filesystem::path(path).parent_path() / L"OptiScaler.ini";
	LogOptiScaler(module, ini);
	GetPrivateProfileStringW(L"FrameGen", L"FGInput", L"auto", value, DWORD(std::size(value)), ini.c_str());
	for (const auto& [name, from] : { std::pair{ L"DLSSG", From::Streamline }, { L"Upscaler", From::HudFix }, { L"FSRFG", From::FsrFg },
		{ L"FSRFG30", From::FsrFg }, { L"XeFG", From::XeFg }, { L"NvngxFG", From::Nvngx } })
	{
		if (!_wcsicmp(value, name))
			return from;
	}
	return From::OptiScaler;
}

void Plugin::LeaveWarpsOff()
{
	// Without a value in the ini, it's the one that it's asked with
	const auto saved = [](const char* key) { return api && api->GetBool(self, key, true) == api->GetBool(self, key, false); };
	if (options.cleanUi || saved("OpticalCompose") || saved("Rdna2Warp"))
		return;
	options.opticalCompose = options.fastWarp = false;
	Log::Info("Optical warp in composition and Rewritten warp: off until they're turned on, they haven't been tried on an Intel GPU");
}

// The mods in the game that may change the frame after its HUDless image, which can come at any time: ReShade's add-ons, RenoDX is one, and
// others for the log only. blames: the add-ons are for the tab too
static void FindMods(bool blames)
{
	std::string addons, others;
	HMODULE modules[1024]{};
	DWORD bytes = 0;
	if (blames && K32EnumProcessModules(GetCurrentProcess(), modules, sizeof(modules), &bytes))
	{
		for (DWORD i = 0; i < (std::min)(bytes / DWORD(sizeof(HMODULE)), DWORD(std::size(modules))); i++)
		{
			wchar_t path[MAX_PATH]{};
			if (const DWORD length = GetModuleFileNameW(modules[i], path, MAX_PATH); !length || length >= MAX_PATH)
				continue;
			const auto file = std::filesystem::path(path).filename().wstring();
			std::string name;
			for (const wchar_t c : file)
				name += c < 128 ? char(c) : '?';
			std::string lower = name;
			std::ranges::transform(lower, lower.begin(), [](char c) { return c >= 'A' && c <= 'Z' ? char(c + 32) : c; });
			if (lower.ends_with(".addon64") || lower.ends_with(".addon"))
				addons += (addons.empty() ? "" : ", ") + name.substr(0, name.rfind('.'));
			else if (lower.ends_with(".asi") || lower.starts_with("reshade"))
				others += (others.empty() ? "" : ", ") + name;
		}
	}
	static std::string logged;
	if (const auto found = addons + "|" + others; blames && found != logged)
	{
		logged = found;
		if (found.size() > 1)
			Log::Info("Cleaner UI: mods in the game that may be why, ReShade's add-ons: {}. Others: {}", addons.empty() ? "none" : addons,
				others.empty() ? "none" : others);
	}
	std::scoped_lock lock(mutex);
	mods = std::move(addons);
}

void Plugin::CleanUiImage(const TunedMap::BareWatch& watch)
{
	hudlessShare = int32_t(watch.share);
	hudlessOther = !watch.use && (watch.late > 50 || watch.early > 50);
	hudlessLacks = watch.lacks;
	hudlessSame = watch.same;
	using Colors = HudlessColors;
	static uint32_t refusals = 0, times = 0; // in a row, and lines
	refusals = watch.refused ? refusals + 1 : 0;
	// With colors that aren't the frame's, they may be learnt. With them and no UI to be seen for a while, the image may have it in it
	if (watch.refused && (watch.matched ? watch.share || refusals >= 8 : watch.differs))
		hudlessColors = watch.matched ? Colors::Refused : Colors::Asked;
	else if (auto asked = Colors::Asked; watch.use && !watch.matched) // it's right as it is, after a loading screen
		hudlessColors.compare_exchange_strong(asked, Colors::Own);
	if (watch.use)
		hudlessUnmatched = false;
	if (refusals && std::has_single_bit(refusals))
		FindMods(!watch.lacks && watch.share && refusals >= 4);
	else if (watch.use)
		FindMods(false);
	if ((refusals && !std::has_single_bit(refusals)) || ++times > 40) // each one at first, then less and less often
		return;
	const char* const then = hudlessNvngx ? "Nothing is cleaned" : "Using UI detection";
	if (refusals > 1)
		Log::Info("Cleaner UI: {} was checked again, {} times in a row now", HudlessName(), refusals);
	if (watch.use && watch.known)
		Log::Info("Cleaner UI: using {}{}, which differs from the frame in {} % of what moves", HudlessName(),
			watch.matched ? " with its colors adapted" : "", watch.share);
	else if (watch.same)
		Log::Info("Cleaner UI: {} is as the frame where something moves: there's no UI now, or it has the UI in it. Nothing is cleaned until it "
			"differs", HudlessName());
	else if (watch.lacks)
		Log::Info("Cleaner UI: {} lacks a part of the scene: it differs from the frame in {} % of what moves, and in {} % that goes along with "
			"the camera, more than markers would be. {} from now on", HudlessName(), watch.share, watch.with, then);
	else if (!watch.use && !watch.share)
		Log::Info("Cleaner UI: {} is as the frame where something moves: it has the UI in it, or there's no UI now. Using UI detection, and "
			"it's checked again in a while", HudlessName());
	else if (!watch.use)
		Log::Info("Cleaner UI: {}{} looks wrong, it differs from the frame in {} % of what moves, more than the UI would be, and of that {} % is "
			"as in the frame before and {} % as in the one after{}. {}, and it's checked again in a while", HudlessName(),
			watch.matched ? " with its colors adapted" : "", watch.share, watch.late, watch.early,
			watch.with ? std::format(". {} % goes along with the camera", watch.with) : "", then);
}

std::string Plugin::HudlessMods()
{
	std::scoped_lock lock(mutex);
	return hudlessUnmatched ? mods : std::string();
}

void Plugin::CleanUiRuns(int32_t active)
{
	constexpr uint32_t Held = 16, Many = 60; // generated frames in a row, and lines
	static int32_t last = -1, logged = -1;
	static uint32_t same = 0, times = 0, gaps = 0;
	const uint32_t before = same;
	const bool gap = (!last || last == 4) && active && active != 4 && before < Held && logged > 0;
	same = std::exchange(last, active) == active ? same + 1 : 1;
	// The menu isn't to change for a frame or two without it. The log tells of those
	if ((active && active != 4) || same >= Held)
		options.cleanUiActive = active;
	if (options.cleanUi && gap && std::has_single_bit(++gaps))
		Log::Info("Cleaner UI runs: {} generated frames in a row went without, time {} that some do", before, gaps);
	if (!options.cleanUi)
		logged = -1; // and it's told again when it's turned on
	else if (same >= Held && active != logged && times < Many)
	{
		logged = active, ++times;
		Log::Info("Cleaner UI runs: {}", active ? CleanUiSource(active) : "not in this composition, or not yet");
	}
}

extern "C" __declspec(dllexport) bool OptiPluginInit(const OptiPluginApi* optiApi, OptiPlugin* plugin)
{
	api = optiApi;
	self = plugin;

	Log::Info("OptiScaler plugin API version {}", api->version);
	// valarck: which build a log is from
	Log::Info("dlssg-to-xefg (Valarck) {}, of {}, commit {} (internal build {})", VLCK_NAME, VLCK_DATE, VLCK_COMMIT, VLCK_BUILD);

	Plugin::optiInput = ReadOptiInput(optiApi);

	Plugin::options.uiInterpolation = api->GetBool(self, "UiInterpolation", Plugin::options.uiInterpolation);
	SetModel(api->GetInt(self, "Model", Plugin::options.model));
	// XmxNetwork=false is the older checkbox: no CM model
	if (Plugin::options.model == 0 && !api->GetBool(self, "XmxNetwork", true))
		Plugin::options.model = XeFGModels::Hlsl;
	Plugin::options.cmFlows = api->GetBool(self, "CmFlows", Plugin::options.cmFlows);
	Plugin::options.shareFlows = api->GetBool(self, "ShareFlows", Plugin::options.shareFlows);
	Plugin::options.halfInputs = api->GetBool(self, "HalfInputs", Plugin::options.halfInputs);
	Plugin::options.sharpBlend = api->GetBool(self, "SharpBlend", Plugin::options.sharpBlend);
	Plugin::options.vkd3dVulkan = api->GetBool(self, "Vkd3dVulkan", Plugin::options.vkd3dVulkan);
	Plugin::options.deepReuse = std::clamp(api->GetInt(self, "DeepReuse", Plugin::options.deepReuse), 1, 6);
	Plugin::options.coarseReuse = std::clamp(api->GetInt(self, "CoarseReuse", Plugin::options.coarseReuse), 1, 6);
	Plugin::options.refineReuse = std::clamp(api->GetInt(self, "RefineReuse", Plugin::options.refineReuse), 1, 6);
	SetReuseMotion(api->GetFloat(self, "ReuseTurnStep", Plugin::options.reuseMotion));
	Plugin::options.directOutput = std::clamp(api->GetInt(self, "DirectOutput", Plugin::options.directOutput), 0, 2);
	Plugin::options.unetScale = std::clamp(api->GetInt(self, "UNetScale", Plugin::options.unetScale), 0, 2);
	SetXmxUploads(api->GetInt(self, "XmxUploads", Plugin::options.xmxUploads));
	Plugin::options.xmxTimeTest = api->GetBool(self, "XmxTimeTest", Plugin::options.xmxTimeTest);
	// The Variant isn't read: WaveMatrices, Wmma and NetworkPort are what earlier versions saved of it, and one that is picked once and
	// forgotten would keep the slower kernels for good

	Plugin::options.mfgCopies = api->GetBool(self, "MfgCopies", Plugin::options.mfgCopies);
	Plugin::options.reuseStagger = api->GetBool(self, "ReuseStagger", Plugin::options.reuseStagger);
	Plugin::options.unetSideHalf = api->GetBool(self, "UNetSideHalf", Plugin::options.unetSideHalf);
	Plugin::options.opticalCompose = api->GetBool(self, "OpticalCompose", Plugin::options.opticalCompose);
	Plugin::options.fastWarp = api->GetBool(self, "Rdna2Warp", Plugin::options.fastWarp);
	Plugin::options.driverOptimizes = api->GetBool(self, "DriverOptimizes", false);
	Plugin::options.fastNetworks = api->GetBool(self, "FastNetworks", Plugin::options.fastNetworks);
	Plugin::options.skipWaits = api->GetBool(self, "SkipWaits", Plugin::options.skipWaits);
	Plugin::options.advanced = api->GetBool(self, "Advanced", false);
	Plugin::options.columnSplat = api->GetBool(self, "ColumnSplat", false);
	Plugin::options.cleanUi = api->GetBool(self, "CleanUi", false);
	if (Plugin::options.cleanUi)
		TurnOnForCleanUi();
	return api->RegisterTab(self, "dlssg-to-xefg (Valarck)", "XeFG replacing DLSS Frame Generation", DrawTab, nullptr);
}
