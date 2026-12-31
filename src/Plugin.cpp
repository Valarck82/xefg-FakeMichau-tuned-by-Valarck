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
	std::string acoFault; // with mutex held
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
	// DLSSG_TO_XEFG_TWEAKS=0 turns off the tweaks that the tab has no switch for, and those in Advanced, to compare.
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

			// FakeMichau's variable for all the tweaks, only 0 does something. Before the ones for one of them, which go over it
			if (given("DLSSG_TO_XEFG_TWEAKS") && setting[0] == '0')
			{
				auto& o = Plugin::options;
				o.directOutput = 0;
				o.mfgCopies = o.opticalCompose = o.fastWarp = o.fastNetworks = o.skipWaits = o.sharpBlend = o.cleanUi = o.halfInputs = false;
			}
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

	// What Cleaner UI goes by, for the menu and the log
	std::string CleanUiSource(int32_t active)
	{
		const std::string name = Plugin::HudlessName();
		const bool matched = Plugin::hudlessColors == Plugin::HudlessColors::Matched;
		if (active == 2 && Plugin::hudlessHeld)
			return name + " isn't of this screen, nothing is cleaned until it's gone";
		if (active == 2)
			return "Using " + name + (matched ? ", with its colors adapted to the frame's" : "");
		if (active == 3)
			return Plugin::hudlessNvngx && Plugin::hudlessSame ? name + " is the same as the frame, nothing to clean" : "Checking " + name + ", move the camera";
		if (active == 4)
			return !Plugin::hudlessProvided ? "Waiting for " + name : matched || Plugin::hudlessShare < 0 ? "Checking " + name :
				name + (Plugin::hudlessLacks ? " lacks a part of the scene" : Plugin::hudlessOther ? " is another frame's" : " looks wrong") +
				", nothing is cleaned";
		if (active == 5)
			return "Using FakeMichau's Cleaner UI, for UI that stands still";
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

	// The same in a few words, for a line of Status
	std::string CleanUiState()
	{
		const auto& o = Plugin::options;
		const auto& offers = Plugin::offers;
		if (!offers.defaultNetwork)
			return "only with model 18";
		if (Plugin::hudlessProvided && !o.uiInterpolation)
			return "idle, UI interpolation is off";
		if (offers.sharpAlone && !o.sharpBlend)
			return "idle, Sharper motion is off";
		if (!offers.cleanUi)
			return "not available here";
		const std::string name = Plugin::HudlessName();
		switch (o.cleanUiActive)
		{
		case 0: return "not running yet";
		case 2: return Plugin::hudlessHeld ? "paused, " + name + " is of another screen" : "using " + name;
		case 3: return Plugin::hudlessNvngx && Plugin::hudlessSame ? "nothing to clean now" : "checking " + name + ", move the camera";
		case 4: return !Plugin::hudlessProvided ? "waiting for " + name : Plugin::hudlessColors == Plugin::HudlessColors::Matched ||
			Plugin::hudlessShare < 0 ? "checking " + name : "paused, " + name + " isn't usable";
		case 5: return "using FakeMichau's";
		default: return "using UI detection";
		}
	}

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
		auto logTooltip = [] { api->ItemTooltip(PathText(ThisModulePath().replace_extension(L".log")).c_str()); };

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

			if (current.vkd3d != Plugin::Vkd3d::None)
			{
				const bool onVulkan = current.vkd3d == Plugin::Vkd3d::Vulkan;
				api->Text(onVulkan ? "Running on vkd3d-proton (Vulkan)" : "Running on vkd3d-proton (D3D12)");
				api->ItemTooltip(onVulkan ? "XeFG runs on the Vulkan device behind vkd3d-proton's D3D12"
					: "XeFG runs on vkd3d-proton's D3D12, not on the Vulkan device behind it");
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
				if (current.waveMatrix == (Plugin::options.acoDxMatrices ? WaveMatrix::Path::AmdIntrinsics : WaveMatrix::Path::DotProduct) &&
					Plugin::options.UseDedicatedAco())
				{
					if (Plugin::options.acoDxStatus == 1 || ((Plugin::acoStatus | Plugin::acoUNet) & 3u))
						line += " ACO";
					else if (Plugin::options.acoDxMeasuring)
						line += " ACO: measuring";
				}
				// XeFG's own shaders run the other parts, all of them until the kernels are compiled
				if (const uint32_t ported = NetworkPort::PortedParts();
					current.waveMatrix != WaveMatrix::Path::None && ported < NetworkPort::Parts)
					line += std::format(" ({} of {} parts)", ported, NetworkPort::Parts);
			}
		}

		api->Text(line.c_str());
		api->ItemTooltip(std::format("{}\n{}", PathText(library.path),
			library.knownBuild ? "Known build" : "Functions found by scanning").c_str());

		if (const auto time = Timing::Get(); active && !current.failed)
		{
			// Always there, or everything below would move when the first times come
			api->Text(time.generated ? std::format("GPU time: {:.3f} ms per fake frame, {:.3f} ms per real frame", time.perGenerated,
				time.perReal).c_str() : "GPU time: ...");
			api->ItemTooltip("What frame generation takes on the GPU, the average of the last 60 real frames.\n"
							 "Measured while this menu is open. Compare settings with this, not with the frame rate.");

			// There for as long as it's on, for the same reason
			if (Plugin::options.cleanUi)
			{
				api->Text(("Cleaner UI: " + CleanUiState()).c_str());
				if (Plugin::offers.cleanUi && Plugin::options.cleanUiActive)
					api->ItemTooltip(CleanUiSource(Plugin::options.cleanUiActive).c_str());
			}
		}

		if (const auto progress = NetworkPort::Progress(); progress.total)
		{
			api->Text(std::format("Variant: preparing kernels {}/{}", progress.done, progress.total).c_str());
			api->ItemTooltip("Generated frames use XeFG's own shaders until the variant's kernels are compiled");
		}
	}

	void DrawSettings()
	{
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
			// Only Intel devices can select a CM network.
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

		api->Disabled(!model.ownKernels || none);

		// Not saved: every start is in Auto
		if (api->Combo("Variant", &item, items, int32_t(std::size(items)), disabled))
			Plugin::options.waveMatrices = values[item];

		api->ItemTooltip(!model.ownKernels ? notForModel.c_str() : none
			? "This GPU or driver can't run any of dlssg-to-xefg's own kernels, so XeFG's shaders run"
			: vulkan
			? "Which kernels run the network, same output with all of them. The grayed ones can't run here.\n"
			  "Stock: XeFG's own shaders.\n"
			  "Auto: Cuda on Nvidia RTX, Coop matrix on RDNA3 and RDNA4, DP4a on RDNA2 and where RADV has no matrices.\n"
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

		const bool hudlessProvided = Plugin::hudlessProvided;
		bool uiInterpolation = !hudlessProvided || Plugin::options.uiInterpolation;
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

	// Keep the user's preset separate from the live atomics. Disabled always
	// publishes the neutral values, even for controls hidden by a model change.
	struct LossySettings
	{
		int32_t deep = 1, coarse = 1, refine = 1, scale = 0;
		float motion = 0.01f;
		bool stagger = false, sides = false, splat = false;

		bool Active() const { return deep > 1 || coarse > 1 || refine > 1 || scale || sides || splat; }
	};
	LossySettings lossy;
	bool lossyEnabled = false;

	void ApplyLossy()
	{
		const auto settings = lossyEnabled ? lossy : LossySettings{};
		auto& o = Plugin::options;
		o.deepReuse = settings.deep;
		o.coarseReuse = settings.coarse;
		o.refineReuse = settings.refine;
		o.unetScale = settings.scale;
		o.reuseMotion = settings.motion;
		o.reuseStagger = settings.stagger;
		o.unetSideHalf = settings.sides;
		if (o.columnSplat.exchange(settings.splat) != settings.splat)
			o.columnSplatActive = false;
		NetworkPort::ResetReuse();
	}

	void LoadLossy()
	{
		const auto& o = Plugin::options;
		lossy.deep = std::clamp(api->GetInt(self, "DeepReuse", o.deepReuse), 1, 6);
		lossy.coarse = std::clamp(api->GetInt(self, "CoarseReuse", o.coarseReuse), 1, 6);
		lossy.refine = std::clamp(api->GetInt(self, "RefineReuse", o.refineReuse), 1, 6);
		lossy.scale = std::clamp(api->GetInt(self, "UNetScale", o.unetScale), 0, 2);
		const float step = api->GetFloat(self, "ReuseTurnStep", o.reuseMotion);
		lossy.motion = std::isfinite(step) ? std::clamp(step, 0.0f, 0.05f) : 0.01f;
		lossy.stagger = api->GetBool(self, "ReuseStagger", o.reuseStagger);
		lossy.sides = api->GetBool(self, "UNetSideHalf", o.unetSideHalf);
		lossy.splat = api->GetBool(self, "ColumnSplat", false);
		// v19 had no master switch. Show any existing active preset as enabled.
		lossyEnabled = api->GetBool(self, "LossyEnabled", lossy.Active());
		ApplyLossy();
	}

	void SaveLossy()
	{
		ApplyLossy();
		api->SetBool(self, "LossyEnabled", lossyEnabled);
		api->SetInt(self, "DeepReuse", lossy.deep);
		api->SetInt(self, "CoarseReuse", lossy.coarse);
		api->SetInt(self, "RefineReuse", lossy.refine);
		api->SetInt(self, "UNetScale", lossy.scale);
		api->SetFloat(self, "ReuseTurnStep", lossy.motion);
		api->SetBool(self, "ReuseStagger", lossy.stagger);
		api->SetBool(self, "UNetSideHalf", lossy.sides);
		api->SetBool(self, "ColumnSplat", lossy.splat);
	}

	void DrawAdvanced()
	{
		const auto& offers = Plugin::offers;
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

		auto& o = Plugin::options;
		static bool open = false;
		if (api->Button("Advanced"))
			open = !open;
		api->ItemTooltip("Show or hide individual quality controls and lossy options.");
		if (!open)
		{
			if (lossyEnabled && lossy.Active())
			{
				api->SameLine();
				api->TextColored(1.0f, 0.85f, 0.2f, 1.0f, "Lossy options active");
			}
			return;
		}
		if (Timing::MeasureState().running)
		{
			api->TextDisabled("Settings are locked during measurement.");
			return;
		}

		const bool ui = !Plugin::hudlessProvided || o.uiInterpolation;
		const bool canClean = offers.cleanUi && (offers.sharpAlone ? o.sharpBlend.load() : (o.fastWarp && o.opticalCompose) || Plugin::warpsByCleanUi) && ui;
		api->Disabled(!canClean);
		bool cleaner = o.cleanUi;
		if (api->Checkbox("Cleaner UI", &cleaner))
		{
			if (Plugin::warpsByCleanUi)
				o.opticalCompose = o.fastWarp = cleaner;
			o.cleanUi = cleaner;
			o.cleanUiActive = 0;
			api->SetBool(self, "AdvancedCleanerUI", cleaner);
		}
		std::string cleanTip = offers.sharpAlone ? "Reduces HUD trails. Requires UI interpolation and Sharper motion."
			: "Reduces HUD trails. Requires UI interpolation and compatible warp shaders.";
		if (Plugin::warpsByCleanUi)
			cleanTip += "\nIt also turns on the optical warp in composition and the rewritten warp, which are off on Intel GPUs without it.";
		cleanTip += "\nStatus says what it's doing.";
		api->ItemTooltip(cleanTip.c_str());
		api->Disabled(false);

		api->Disabled(!offers.defaultNetwork);
		bool sharper = o.sharpBlend;
		if (api->Checkbox("Sharper motion", &sharper))
		{
			o.sharpBlend = sharper;
			o.sharpActive = o.cleanUiActive = 0;
			api->SetBool(self, "AdvancedSharperMotion", sharper);
		}
		api->ItemTooltip("Keeps moving textures detailed. Requires model 18.");
		api->Disabled(false);

		if (offers.driverOptimizes)
		{
			// Only the dll's own warps need it
			api->Disabled(!(offers.ownPasses && o.opticalCompose && o.fastWarp));
			bool optimizes = o.driverOptimizes;
			if (api->Checkbox("Keep driver optimization on", &optimizes))
			{
				o.driverOptimizes = optimizes;
				Timing::ResetWindow();
				api->SetBool(self, "AdvancedDriverOptimization", optimizes);
			}
			api->ItemTooltip("Asks NVIDIA's driver to keep optimizing shaders while frame generation runs. It can lower frame\n"
				"generation's GPU time on some RTX cards. It's for the game's shaders too and may lower its frame rate, so it's off by\n"
				"default: turn it on if frame generation takes more GPU time than it should. Give it a minute after each change. Same image.");
			api->Disabled(false);
		}

		if (o.acoDxAvailable)
		{
			const bool matrices = o.acoDxMatrices;
			auto& enabled = matrices ? o.acoMatricesEnabled : o.acoEnabled;
			const bool canAco = (matrices || (o.fastNetworks && offers.fastNetworks)) && !o.acoDxWrong;
			api->Disabled(!canAco);
			bool aco = canAco && enabled;
			if (api->Checkbox("ACO", &aco))
			{
				enabled = aco;
				o.acoDxStatus = 0;
				o.acoDxSlower = o.acoDxMeasuring = false;
				Plugin::acoStatus = 0;
				Plugin::acoUNet = 0;
				NetworkPort::ResetReuse();
				Timing::ResetWindow();
				api->SetBool(self, matrices ? "AdvancedACOMatrices" : "AdvancedACO", aco);
			}
			api->ItemTooltip(o.acoDxWrong ? "Off: on this graphics driver the dedicated kernels don't give the same result as the regular ones. Another driver version may. The log has the details." : matrices ?
				"Runs the networks on Overclockers' kernels (XeFG-Native-ACO), made with ACO, Mesa's compiler, where they are faster than the regular ones and give the same result. New on RDNA 3 and 4, so it starts off: if the game freezes with it, leave it off. There may be some stutter for the first seconds after it turns on, about 30: it is comparing both." :
				"Uses dedicated RDNA 2 kernels with DP4a where they are faster and give the same result as the regular ones. The regular ones take over if they don't. There may be some stutter for the first seconds after it turns on, about 30, also when the game starts: it is comparing both.");
			api->Disabled(false);
			if (aco && o.acoDxMeasuring)
				api->TextDisabled("ACO: measuring");
			else if (aco && o.acoDxSlower)
				api->TextDisabled("ACO: not faster on this GPU, using the regular shaders");
			if (o.acoDxWrong)
			{
				std::string found;
				{
					std::scoped_lock lock(mutex);
					found = acoFault;
				}
				api->TextDisabled(("ACO is off: its result was wrong on this GPU and driver\n" + found).c_str());
			}
		}

		if (api->Checkbox("Lossy options", &lossyEnabled))
			SaveLossy();
		api->ItemTooltip("Off disables all options below and remembers your preset.");
		if (!lossyEnabled)
			return;
		api->TextColored(1.0f, 0.85f, 0.2f, 1.0f, "These settings can reduce image quality.");
		if (api->Button("Maximum savings"))
		{
			lossy = { 6, 6, 6, 2, 0.01f, true, false, true };
			SaveLossy();
		}
		api->ItemTooltip("Enables staggered reuse, half-resolution U-Net and faster splat where supported.");
		api->SameLine();
		if (api->Button("Restore defaults"))
		{
			lossy = {};
			lossyEnabled = false;
			SaveLossy();
			return;
		}
		api->ItemTooltip("Reset just the lossy preset to full quality and switch it off.");

		// What this device or mode has no use for isn't shown (Plugin::Offers). The preset sets them too, but they stay idle.
		const auto every = [](const char* label, int32_t& option, const char* tooltip)
			{
				int32_t value = option;
				if (api->SliderInt(label, &value, 1, 6, value <= 1 ? "off" : "1 of every %d"))
				{
					option = std::clamp(value, 1, 6);
					SaveLossy();
				}
				api->ItemTooltip(tooltip);
			};

		if (offers.reuse)
		{
			every("Reuse U-Net deep layers", lossy.deep,
				"Runs U-Net layers 2-6 once every N evaluations per frame position, the saved output in between.\n"
				"With the Stock variant only at 2X.");

			every("Reuse coarse flow net", lossy.coarse,
				"The coarse flow net runs in full on 1 of every N real frames (its head every time).");
			every("Reuse refinement flow net", lossy.refine,
				"The refinement flow net's deep layers run on 1 of every N real frames. Watch fast moving edges.");

			float motion = lossy.motion;
			if (api->SliderFloat("Anti-ghosting on camera turns", &motion, 0.0f, 0.03f,
				motion <= 0.0f ? "off" : "%.3f (lower = safer)"))
			{
				lossy.motion = std::isfinite(motion) ? std::clamp(motion, 0.0f, 0.03f) : 0.01f;
				SaveLossy();
			}
			api->ItemTooltip("With Reuse on: each time the camera's turning changes by this much, reuse drops one step,\n"
							 "and climbs back once the turn is steady. Lower = safer, higher = saves more. 0 = off.");

			if (api->Checkbox("Stagger reuse full runs", &lossy.stagger))
				SaveLossy();
			api->ItemTooltip("With Reuse on: each reused part runs in full on a different real frame, so frame times stay\n"
							 "even. Same savings on average.");
		}

		if (offers.unetScale)
		{
			const char* const scaleItems[] = { "Full (as Intel's)", "3/4", "1/2" };
			int32_t scale = lossy.scale;
			const bool scaleDisabled[] = { false, !offers.unetThreeQuarters, false };
			if (scaleDisabled[scale])
				scale = 0; // what it runs at
			if (api->Combo("U-Net resolution", &scale, scaleItems, 3, scaleDisabled))
			{
				lossy.scale = std::clamp(scale, 0, 2);
				SaveLossy();
			}
			api->ItemTooltip("XeFG's blending network (its biggest cost) at 3/4 or 1/2 size per axis: faster, softer edges on\n"
							 "moving things, UI text can flicker without HUDless. With all variants but LinAlg, 3/4 only with DP4a.");

			if (api->Checkbox("Side frames' U-Net at 1/2 (3X and up)", &lossy.sides))
				SaveLossy();
			api->ItemTooltip("3X: the 2nd generated frame, 4X and up: the frames away from the middle run the U-Net at 1/2,\n"
							 "the rest at the resolution above. UI text can flicker on them without HUDless. With\n"
							 "all variants but LinAlg.");
		}

		if (offers.columnSplat)
		{
			const bool fits = offers.columnSplatFits;
			api->Disabled(!fits || !Plugin::options.fastWarp || !Plugin::options.opticalCompose);
			if (api->Checkbox("Faster splat", &lossy.splat))
				SaveLossy();
			std::string splatTip = "XeFG moves every motion vector to where it lands in the generated frame. This does it with half the\n"
							 "writes, so it saves the most while things move. Edges of moving objects become less defined, as\n"
							 "the original splat fills them in. Needs a game with inverted\n"
							 "depth and motion vectors smaller than the output: it's grayed out in others.";
			if (Plugin::warpsByCleanUi)
				splatTip += "\nOn this GPU it also needs Cleaner UI on.";
			api->ItemTooltip(splatTip.c_str());
			api->Disabled(false);
			if (!fits)
				api->TextDisabled("Not for this game's depth and motion vectors");
			else if (lossy.splat)
				api->Text(Plugin::options.columnSplatActive ? "Last splat: ours" : "Last splat: XeFG's or pending");
		}
	}

	void DrawDebug()
	{
		api->Section("Debug");

		bool debugLines = Plugin::options.debugLines;
		if (api->Checkbox("Debug lines", &debugLines))
			Plugin::options.debugLines = debugLines;
		api->ItemTooltip("XeFG draws debug lines into the frames it generated. Not saved.");

		bool overlay = Plugin::options.cleanUiOverlay;
		if (api->Checkbox("Show Cleaner UI detection", &overlay))
			Plugin::options.cleanUiOverlay = overlay;
		api->ItemTooltip(Plugin::options.cleanUiActive == 5 ? "Colors what Cleaner UI found, only in fake frames, so it flickers. By FakeMichau. Not saved.\n"
			"Green: UI that is held. Yellow: marked too, but it changes or is next to UI, XeFG interpolates it.\n"
			"Purple: a see-through panel. Blue: scene that a copy of the UI is kept out of."
			: "Colors what Cleaner UI found, only in fake frames, so it flickers. After FakeMichau's Show. Not saved.\n"
			"Needs Cleaner UI on, in a game that gives a HUDless image.\n"
			"Green: UI that stays. Yellow: UI that moves, changes, comes or goes.\n"
			"Purple: marks that the game draws in its HUDless image too, as a scope's lines.\n"
			"Blue dots: scene made without copies of the UI next to it. No color: left to XeFG.");

		bool profile = Plugin::options.profile;
		if (api->Checkbox("Per-dispatch profile (log)", &profile))
			Plugin::options.profile = profile;
		api->ItemTooltip("Writes the GPU time of every XeFG dispatch to the log every 10 s. Costs ~40 us per\n"
						 "dispatch while on, so the times above go up. Not saved.");
	}

	void DrawTab(void*)
	{
		DrawStatus();
		DrawSettings();
		DrawAdvanced();
		DrawDebug();
	}
} // namespace

void Plugin::Report(const Status& reported)
{
	std::scoped_lock lock(mutex);
	status = reported;
	reportedAt = GetTickCount64();
}

void Plugin::ReportAcoFault(std::string found)
{
	std::scoped_lock lock(mutex);
	acoFault = std::move(found);
}

void Plugin::LogOptions(uint32_t generatedFrames)
{
	const auto& o = Plugin::options;
	const std::pair<const char*, int32_t> now[] = { { "generated frames", int32_t(generatedFrames) }, { "model", o.model },
		{ "variant", int32_t(o.waveMatrices.load()) }, { "UI interpolation", o.uiInterpolation },
		{ "sharper motion", o.sharpBlend }, { "cleaner UI", o.cleanUi }, { "direct output", o.directOutput }, { "MFG copies", o.mfgCopies },
		{ "optical warp", o.opticalCompose }, { "rewritten warp", o.fastWarp }, { "faster networks", o.fastNetworks }, { "ACO chosen", o.acoDxMatrices ? o.acoMatricesEnabled.load() : o.acoEnabled.load() }, { "ACO on DX12", o.UseDedicatedAco() }, { "skip waits", o.skipWaits },
		{ "faster splat", o.columnSplat }, { "shared flows", o.shareFlows }, { "reuse deep", o.deepReuse }, { "coarse", o.coarseReuse },
		{ "refinement", o.refineReuse }, { "staggered", o.reuseStagger }, { "U-Net scale", o.unetScale }, { "side frames at 1/2", o.unetSideHalf },
		{ "reduced inputs", o.halfInputs }, { "driver optimization", o.driverOptimizes }, { "debug lines", o.debugLines }, { "show cleaner UI", o.cleanUiOverlay } };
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
	// Whoever chose them in an older build's menu keeps them. One saved as off isn't a choice for the warps
	if (api && (api->GetBool(self, "QualityTweaks", false) || api->GetBool(self, "OpticalCompose", false) || api->GetBool(self, "Rdna2Warp", false)))
		return;
	warpsByCleanUi = true;
	if (api && api->GetBool(self, "AdvancedCleanerUI", false))
		return;
	options.cleanUi = options.opticalCompose = options.fastWarp = false;
	Log::Info("Optical warp in composition and Rewritten warp: off on Intel until Cleaner UI is turned on");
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
	if (watch.again) // says nothing of the image
		return;
	// With colors that aren't the frame's, they may be learnt. With them and no UI to be seen for a while, the image may have it in it
	// The colors may have changed too while nothing is alike, as when an effect is turned on
	if ((watch.refused || (watch.holds && !watch.matched)) && (watch.matched ? watch.share || refusals >= 8 : watch.differs))
		hudlessColors = watch.matched ? Colors::Refused : Colors::Asked;
	else if (auto asked = Colors::Asked; watch.use && !watch.matched) // it's right as it is, after a loading screen
		hudlessColors.compare_exchange_strong(asked, Colors::Own);
	hudlessRough = watch.rough;
	hudlessHeld = watch.holds;
	if (watch.matched && watch.known)
		hudlessTrust = watch.holds ? Trusted - 1 : Trusted;
	if (watch.use)
		hudlessUnmatched = false;
	if (refusals && std::has_single_bit(refusals))
		FindMods(!watch.lacks && watch.share && refusals >= 4);
	else if (watch.use)
		FindMods(false);
	if ((refusals && !std::has_single_bit(refusals)) || ++times > 120) // each one at first, then less and less often
		return;
	const char* const then = hudlessNvngx ? "Nothing is cleaned" : "Using UI detection";
	if (refusals > 1)
		Log::Info("Cleaner UI: {} was checked again, {} times in a row now", HudlessName(), refusals);
	if (watch.holds)
		Log::Info("Cleaner UI: nothing in the frame is as in {}, as with a menu over the scene. It goes on when that is gone", HudlessName());
	else if (watch.use && watch.known)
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

// Whether Cleaner UI comes and goes for single pairs, which neither CleanUiImage nor CleanUiRuns see: only the shaders know
void Plugin::CleanUiPairs(TunedMap::BareWatch& watch)
{
	constexpr uint32_t Every = 300, Many = 40; // pairs, and lines
	static uint32_t times = 0;
	static bool told = false; // that there were none
	if (watch.pairsSeen < Every)
		return;
	const uint32_t seen = std::exchange(watch.pairsSeen, 0), off = std::exchange(watch.pairsOff, 0), turns = std::exchange(watch.timesOff, 0);
	if ((!off && told) || times >= Many)
		return;
	told = !off, ++times;
	Log::Info("Cleaner UI: of the last {} real frames, {} came with another frame's image from {}, {} times apart, and nothing was cleaned there",
		seen, off, HudlessName(), turns);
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
	Plugin::options.vkd3dVulkan = api->GetBool(self, "Vkd3dVulkan", Plugin::options.vkd3dVulkan);
	LoadLossy();
	SetXmxUploads(api->GetInt(self, "XmxUploads", Plugin::options.xmxUploads));
	Plugin::options.xmxTimeTest = api->GetBool(self, "XmxTimeTest", Plugin::options.xmxTimeTest);
	// The Variant isn't read: WaveMatrices, Wmma and NetworkPort are what earlier versions saved of it, and one that is picked once and
	// forgotten would keep the slower kernels for good

	// Off unless it was turned on by hand, as the key is only written when the switch is used. Not DriverOptimizes, which a test build before v18.1 also saved as false without being asked to
	Plugin::options.driverOptimizes = api->GetBool(self, "AdvancedDriverOptimization", false);
	// Always on, as in FakeMichau's build: the menu has no switch for them, so QualityTweaks, PerformanceTweaks and Tweaks, which older
	// builds saved, aren't read, or whoever had them off couldn't turn them on again. DLSSG_TO_XEFG_TWEAKS=0 turns them off to compare
	Plugin::options.acoEnabled = api->GetBool(self, "AdvancedACO", true);
	Plugin::options.acoMatricesEnabled = api->GetBool(self, "AdvancedACOMatrices", false);
	Plugin::options.sharpBlend = Plugin::options.sharpBlend && api->GetBool(self, "AdvancedSharperMotion", true);
	Plugin::options.cleanUi = Plugin::options.cleanUi && api->GetBool(self, "AdvancedCleanerUI", true);
	return api->RegisterTab(self, "dlssg-to-xefg (Valarck)", "XeFG replacing DLSS Frame Generation", DrawTab, nullptr);
}
