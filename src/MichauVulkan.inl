// Included inside NetworkPort.cpp, before RecordBlend. FakeMichau's Sharper motion and Cleaner UI as his build has them (0e71a09), for the
// Vulkan games where the dll's own composition isn't used (D3D12OnVk::SharpAlone). Two parts, his RecordStem and the rest of his RecordBlend:
// XeFG's stem goes by a motion map and stores no warps, and his blend samples the ones it reads. Cleaner UI's passes find the interface that
// stands still and the see-through panels once per pair of real frames, next to the map, and the blend holds them.
// Left out of his: model 17's, his kernels with grouped reads, the depth's quarters, and the strength of his menu.

constexpr uint32_t MichauStrength = 100; // of Cleaner UI, in %, his default

// One of these couldn't be created: what goes without it. Null: it's another
const char* MichauKernelFailed(const uint8_t* blob)
{
	const auto among = [blob](std::initializer_list<const uint8_t*> kernels) { return std::ranges::find(kernels, blob) != kernels.end(); };
	if (among({ XeFGCentre, XeFGCentreSums, XeFGCentreMoves, SharpBlendCentre }))
	{
		port.centreFailed = true;
		return "Cleaner UI's middle of the screen";
	}
	if (among({ XeFGStillUi, XeFGStillUiKnown, XeFGStillUiGrown, XeFGPanels, XeFGPanelsFound, SharpBlendStill, SharpBlendStillHalf }))
	{
		port.stillFailed = true;
		return "Cleaner UI by FakeMichau's passes";
	}
	if (blob == XeFGMotionMapColumns)
	{
		port.columnMapFailed = true;
		return "Faster splat with FakeMichau's motion map";
	}
	if (among({ XeFGMotionMap, XeFGMotionMapInverted, XeFGStemMap, XeFGStemMapWhole, SharpBlendMap, SharpBlendMapHalf, SharpBlendMapWhole,
		SharpBlendMapWholeHalf }))
	{
		port.mapFailed = true;
		return "FakeMichau's motion map";
	}
	return nullptr;
}

// XeFG's stems for depth and motion vectors smaller than the output, the ones that can go by the map. inverted: depth 1 is near
bool MichauStem(const Shader& stem, bool& inverted)
{
	switch (stem.known ? stem.known->hash : 0)
	{
	case 0x34de9edabd9d6241: case 0xeb22e9f2b50412ad:
		inverted = false;
		return true;
	case 0x0e500914f10bb805: case 0x650b97d5a03a5927:
		inverted = true;
		return true;
	}
	return false;
}

// The two real frames are all of their textures, by the stem's constants
bool WholeFrames(const std::vector<uint32_t>& s)
{
	const auto whole = [&s](size_t rect, size_t texel)
		{
			return !s[rect] && !s[rect + 1] && std::abs(std::bit_cast<float>(s[texel]) * float(s[rect + 2]) - 1.0f) < 1e-4f &&
				std::abs(std::bit_cast<float>(s[texel + 1]) * float(s[rect + 3]) - 1.0f) < 1e-4f;
		};
	return whole(0, 42) && whole(4, 44);
}

Blob MichauBlend(bool half, bool whole, bool still)
{
	if (still)
		return half ? B(SharpBlendStillHalf) : B(SharpBlendStill);
	if (whole)
		return half ? B(SharpBlendMapWholeHalf) : B(SharpBlendMapWhole);
	return half ? B(SharpBlendMapHalf) : B(SharpBlendMap);
}

// buffer has room for size. The one before may still be in flight
bool MichauBuffer(ComPtr<ID3D12Resource>& buffer, uint64_t size)
{
	if (buffer && buffer->GetDesc().Width >= size)
		return true;
	if (buffer)
		port.retired.push_back(std::move(buffer));
	buffer = CreateBuffer(size);
	return buffer != nullptr;
}

// The square in the middle of the screen that crosshairs and hit markers are cleaned in, 256 pixels at 1440p. 0: none
uint32_t MichauCentreSide(uint32_t width, uint32_t height)
{
	const uint32_t side = (height * 8 / 45 + 32) / 64 * 64;
	return side < 128 ? (height >= 256 && width >= 256 ? 128u : 0u) : side > width ? 0u : side;
}

// Where it starts. On whole quads, and in the middle: XeFGCentre.hlsl looks for what is on both sides of it
constexpr uint32_t MichauCentreFrom(uint32_t output, uint32_t side) { return (output - side) / 2 & ~1u; }

// The square of the game's two images without interface, in buffers for XeFGCentre.hlsl. ten: the frames are of 10 bits. False: there are none
// of the output's size and with the frames' values
bool CopyCentres(Recording& r, uint32_t width, uint32_t height, uint32_t side, bool ten, uint32_t& format)
{
	if (!side || !r.uiBare[0] || !r.uiBare[1])
		return false;
	const auto desc = r.uiBare[0]->GetDesc(), newer = r.uiBare[1]->GetDesc();
	if (desc.Format != newer.Format || desc.Width != width || desc.Height != height || newer.Width != width || newer.Height != height)
		return false;
	DXGI_FORMAT typed;
	switch (desc.Format)
	{
	case DXGI_FORMAT_R8G8B8A8_TYPELESS: case DXGI_FORMAT_R8G8B8A8_UNORM: case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:
		format = 0, typed = DXGI_FORMAT_R8G8B8A8_UNORM;
		break;
	case DXGI_FORMAT_B8G8R8A8_TYPELESS: case DXGI_FORMAT_B8G8R8A8_UNORM: case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:
		format = 1, typed = DXGI_FORMAT_B8G8R8A8_UNORM;
		break;
	case DXGI_FORMAT_R10G10B10A2_TYPELESS: case DXGI_FORMAT_R10G10B10A2_UNORM:
		format = 2, typed = DXGI_FORMAT_R10G10B10A2_UNORM;
		break;
	default:
		return false;
	}
	if (ten != (format == 2))
		return false;

	for (int i = 0; i < 2; i++)
		if (!MichauBuffer(port.centreBare[i], uint64_t(side) * side * 4))
			return false;
	const uint32_t left = MichauCentreFrom(width, side), top = MichauCentreFrom(height, side);
	const D3D12_BOX box{ left, top, 0, left + side, top + side, 1 };
	// D3D12OnVk's images are in one layout for all of this, and its buffers in no state
	for (int i = 0; i < 2; i++)
	{
		D3D12_TEXTURE_COPY_LOCATION to{ port.centreBare[i].Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT };
		to.PlacedFootprint = { 0, { typed, side, side, 1, side * 4 } };
		D3D12_TEXTURE_COPY_LOCATION from{ r.uiBare[i], D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
		from.SubresourceIndex = 0;
		r.list->CopyTextureRegion(&to, 0, 0, 0, &from, &box);
	}
	UavBarrier(r.list);
	return true;
}

// Cleaner UI's passes for the pair, next to the map's. constants: the stem's
void RecordStillUi(Recording& r, const std::vector<uint32_t>& constants, bool centre)
{
	const uint32_t width = constants[8], height = constants[9];
	const uint32_t columns = (width + 15) / 16, rows = (height + 15) / 16, panelColumns = (width + 3) / 4, panelRows = (height + 3) / 4;
	const D3D12_GPU_DESCRIPTOR_HANDLE inputs[] = { Descriptor(r.stem, Srv, 2), Descriptor(r.stem, Srv, 3), Descriptor(r.stem, Srv, 4) };
	const auto find = [&](const uint8_t* kernel, UINT x, UINT y)
		{
			Use(r.list, K(kernel));
			setConstants(r.list, 0, 51, constants.data(), 0);
			for (UINT i = 0; i < std::size(inputs); i++)
				setTable(r.list, 1 + i, inputs[i]);
			setUav(r.list, 1 + UINT(std::size(inputs)), port.stillUi->GetGPUVirtualAddress());
			dispatch(r.list, x, y, 1);
		};
	find(XeFGStillUi, (columns + 1) / 2, rows);
	find(XeFGPanels, (panelColumns + 15) / 16, (panelRows + 7) / 8);

	const uint32_t side = MichauCentreSide(width, height);
	const uint32_t square[] = { width, height, MichauCentreFrom(width, side), MichauCentreFrom(height, side), side, port.centreFormat };
	if (centre)
	{
		Use(r.list, K(XeFGCentre));
		setConstants(r.list, 0, UINT(std::size(square)), square, 0);
		setTable(r.list, 1, inputs[0]);
		setTable(r.list, 2, inputs[1]);
		setSrv(r.list, 3, port.centreBare[0]->GetGPUVirtualAddress());
		setSrv(r.list, 4, port.centreBare[1]->GetGPUVirtualAddress());
		setUav(r.list, 5, port.stillUi->GetGPUVirtualAddress());
		dispatch(r.list, side / 8, side / 8, 1);
	}

	// The panels' passes and these don't read each other's
	const uint32_t known[] = { width, height, port.stillTurn ^= 1 };
	const auto settle = [&](const uint8_t* kernel, UINT x, UINT y)
		{
			Use(r.list, K(kernel));
			setConstants(r.list, 0, UINT(std::size(known)), known, 0);
			setUav(r.list, 1, port.stillUi->GetGPUVirtualAddress());
			dispatch(r.list, x, y, 1);
		};
	// The middle's own two, which go by its tiles alone: whether its interface moves (his c2ee449)
	const auto middle = [&](const uint8_t* kernel)
		{
			if (!centre)
				return;
			Use(r.list, K(kernel));
			setConstants(r.list, 0, UINT(std::size(square)), square, 0);
			setUav(r.list, 1, port.stillUi->GetGPUVirtualAddress());
			dispatch(r.list, (side / 8 + 7) / 8, (side / 8 + 7) / 8, 1);
		};
	UavBarrier(r.list);
	settle(XeFGPanelsFound, (panelColumns + 15) / 16, (panelRows + 7) / 8);
	settle(XeFGStillUiKnown, (columns + 7) / 8, (rows + 7) / 8);
	middle(XeFGCentreSums);
	UavBarrier(r.list);
	settle(XeFGStillUiGrown, (columns + 7) / 8, (rows + 7) / 8);
	middle(XeFGCentreMoves);
}

// XeFG's stem by the motion map, for which XeFG's own blend couldn't run afterwards: only once the sharp blend ran after this stem, which says
// that all it takes is there. False: nothing was recorded, XeFG's has to run. Else r has XeFG's state no more
bool RecordMichauStem(Recording& r)
{
	ComPtr<ID3D12Device> device;
	bool inverted = false;
	const auto* s = Constants(r.stem, 6);
	if (!r.stem.shader->blended || !MichauStem(*r.stem.shader, inverted) || !s || s->size() < 51 ||
		FAILED(r.list->GetDevice(IID_PPV_ARGS(&device))) || !D3D12OnVk::SharpAlone(device.Get()) || !Prepare(device.Get()) || port.mapFailed)
		return false;

	const auto value = [s](size_t i) { return std::bit_cast<float>((*s)[i]); };
	const uint32_t width = (*s)[12], height = (*s)[13];
	// The splat has a cell for every motion vector, and the jitter takes no pixel past the map's border
	if (!width || !height || (*s)[16] != width || (*s)[17] != height || !(std::abs(value(22)) < 1.0f) || !(std::abs(value(23)) < 1.0f) ||
		!(value(50) > 0.0f && value(50) < 1.0f))
		return false;

	const bool whole = WholeFrames(*s), half = HalfFloats(device.Get());
	const Blob map = inverted ? B(XeFGMotionMapInverted) : B(XeFGMotionMap), stem = whole ? B(XeFGStemMapWhole) : B(XeFGStemMap);
	if (!Ready(device.Get(), { map, stem, MichauBlend(half, whole, false) }))
		return false;

	const D3D12_GPU_DESCRIPTOR_HANDLE mapInputs[] = { Descriptor(r.stem, Srv, 4), Descriptor(r.stem, Srv, 5), Descriptor(r.stem, Srv, 8) };
	constexpr auto Cbv = D3D12_DESCRIPTOR_RANGE_TYPE_CBV;
	const D3D12_GPU_DESCRIPTOR_HANDLE inputs[] = { Descriptor(r.stem, Srv, 0), Descriptor(r.stem, Srv, 2), Descriptor(r.stem, Srv, 3),
		Descriptor(r.stem, Srv, 4), Descriptor(r.stem, Srv, 6), Descriptor(r.stem, Cbv, 2), Descriptor(r.stem, Cbv, 3), Descriptor(r.stem, Cbv, 4),
		Descriptor(r.stem, Uav, 0) };
	const auto missing = [](const auto& d) { return !d.ptr; };
	if (std::ranges::any_of(mapInputs, missing) || std::ranges::any_of(inputs, missing))
		return false;

	// Four words a cell, and one of border on each side
	if (!MichauBuffer(port.motionMap, uint64_t(width + 2) * (height + 2) * 16))
	{
		port.mapFailed = true;
		Log::Error("FakeMichau's motion map: no memory for it");
		return false;
	}

	// Cleaner UI, without it until its kernels are there
	const uint32_t shownWidth = (*s)[8], shownHeight = (*s)[9], side = MichauCentreSide(shownWidth, shownHeight);
	if (r.stillFirst)
		port.stillMade = port.centreMade = false;
	bool still = r.stillUi && whole && !port.stillFailed && Ready(device.Get(), { B(XeFGStillUi), B(XeFGStillUiKnown), B(XeFGStillUiGrown),
		B(XeFGPanels), B(XeFGPanelsFound), MichauBlend(half, whole, true) });
	if (still)
	{
		// Twenty words for each 16x16 pixels, for the panels eight for each 4x4, and the middle square's tiles, six words
		// each, and two images
		const uint64_t size = uint64_t((shownWidth + 15) / 16) * ((shownHeight + 15) / 16) * 20 * 4 +
			uint64_t((shownWidth + 3) / 4) * ((shownHeight + 3) / 4) * 8 * 4 + (uint64_t(side / 8) * (side / 8) * 6 + uint64_t(side) * side * 2) * 4;
		// Its planes go by the output's size, and what is known is kept from pair to pair: of another one it would be read as interface that
		// isn't there. A new buffer is all zeros
		if (port.stillUi && (port.stillSize[0] != shownWidth || port.stillSize[1] != shownHeight))
			port.retired.push_back(std::move(port.stillUi));
		port.stillSize[0] = shownWidth, port.stillSize[1] = shownHeight;
		const auto* before = port.stillUi.Get();
		still = MichauBuffer(port.stillUi, size);
		if (port.stillUi.Get() != before)
			port.stillMade = port.centreMade = false;
		if (!still)
		{
			port.stillFailed = true;
			Log::Error("Cleaner UI by FakeMichau's passes: no memory for it");
		}
	}
	const bool find = still && !std::exchange(port.stillMade, true);
	if (find)
	{
		// The copies go first, whatever is on the list
		const bool ten = r.stem.shader->known->size == 42068;
		port.centreMade = !port.centreFailed && r.uiBare[0] && r.uiBare[1] && Ready(device.Get(), { B(XeFGCentre), B(XeFGCentreSums),
			B(XeFGCentreMoves), B(SharpBlendCentre) }) &&
			CopyCentres(r, shownWidth, shownHeight, side, ten, port.centreFormat);
	}

	auto constants = *s;
	if (still)
		constants[49] |= MichauStrength << 8 | (port.stillTurn ^ 1) << 17;

	// Faster splat (TunedSplat.inl), by valarck: his motion map with another way to read the splat
	const bool able = inverted && Plugin::options.columnSplat && !port.columnMapFailed && Ready(device.Get(), { B(XeFGMotionMapColumns) });

	static bool logged = false;
	if (!std::exchange(logged, true))
		Log::Info("Sharper motion: FakeMichau's, by a motion map of {}x{}", width, height);
	static bool stillLogged = false;
	if (still && !std::exchange(stillLogged, true))
		Log::Info("Cleaner UI: FakeMichau's, in {}x{}", shownWidth, shownHeight);

	const bool columns = D3D12OnVk::ColumnsForMap(r.list, mapInputs[2], width, height, able);
	Use(r.list, K(columns ? XeFGMotionMapColumns : map.data));
	setConstants(r.list, 0, 51, constants.data(), 0);
	for (UINT i = 0; i < std::size(mapInputs); i++)
		setTable(r.list, 1 + i, mapInputs[i]);
	setUav(r.list, 1 + UINT(std::size(mapInputs)), port.motionMap->GetGPUVirtualAddress());
	// Groups of 16x16 cells
	dispatch(r.list, (width + 2 + 15) / 16, (height + 2 + 15) / 16, 1);
	if (find)
		RecordStillUi(r, constants, port.centreMade);
	UavBarrier(r.list);

	Use(r.list, K(stem.data));
	setConstants(r.list, 0, 51, constants.data(), 0);
	for (UINT i = 0; i < std::size(inputs); i++)
		setTable(r.list, 1 + i, inputs[i]);
	setUav(r.list, 1 + UINT(std::size(inputs)), port.motionMap->GetGPUVirtualAddress());
	dispatch(r.list, r.stem.groups[0], r.stem.groups[1], r.stem.groups[2]);
	r.still = still;
	return true;
}

// XeFG's blend after RecordMichauStem. Its kernels are there, whatever failed since. Failed: XeFG's passes aren't as expected
Result RecordMichauBlend(Recording& r, const Capture& blend)
{
	ComPtr<ID3D12Device> device;
	const auto* s = Constants(r.stem, 6);
	const auto* b = Constants(blend);
	if (!s || !b || b->size() < 16 || FAILED(r.list->GetDevice(IID_PPV_ARGS(&device))))
		return Result::Failed;

	// The stem's inputs, then the blend's, in the order of the shader's registers
	std::vector<D3D12_GPU_DESCRIPTOR_HANDLE> inputs{ Descriptor(r.stem, Srv, 2), Descriptor(r.stem, Srv, 3), Descriptor(r.stem, Srv, 4),
		Descriptor(r.stem, Srv, 6), Descriptor(blend, Srv, 0), Descriptor(r.stem, Srv, 0) };
	for (UINT i = 5; i <= 10; i++)
		inputs.push_back(Descriptor(blend, Srv, i));
	const auto output = Descriptor(blend, Uav, 0);
	if (!output.ptr || std::ranges::any_of(inputs, [](const auto& d) { return !d.ptr; }))
		return Result::Failed;

	// Cleaner UI's planes go by the stem's output size
	if (r.still && ((*b)[12] != (*s)[8] || (*b)[13] != (*s)[9]))
		r.still = false;

	const float t = std::bit_cast<float>((*s)[50]);
	const uint32_t constants[] = {
		(*b)[12], (*b)[13], (*b)[8], (*b)[9],   // the output's size and base
		(*s)[0], (*s)[1], (*s)[4], (*s)[5],     // the two real frames' bases
		(*s)[2], (*s)[3], (*s)[6], (*s)[7],     // and sizes
		(*s)[42], (*s)[43], (*s)[44], (*s)[45], // 1 / their textures' sizes
		(*s)[12], (*s)[13], (*s)[32], (*s)[33], // the motion vectors' size and base
		(*s)[16], (*s)[17], (*s)[20], (*s)[21], // the splat's size, the vectors' scale to it
		(*s)[26], (*s)[27], (*s)[22], (*s)[23], // a cell in output pixels, their offset
		std::bit_cast<uint32_t>(t / (1.0f - t)), r.still ? MichauStrength << 8 | (Plugin::options.cleanUiOverlay ? 1u << 16 : 0u) : 0u, // bit 16: colors what was found
		(*b)[0], (*b)[1], (*b)[2], (*b)[3],     // the back buffer's and the UI's base
		(*b)[4], (*b)[5], (*b)[14],             // the HUD-less color's, the UI mode
		(*s)[46],                               // the flow's row
		(*s)[36], (*s)[37], (*s)[38], (*s)[39], // its size and the output's that belongs to it
		(*s)[10], (*s)[11],                     // 1 / the output's size
		(*s)[47], (*s)[50] };                   // the flow's scale, the time
	static_assert(std::size(constants) == 46);

	const auto run = [&](const uint8_t* kernel, const uint32_t* words, UINT x, UINT y)
		{
			Use(r.list, K(kernel));
			setConstants(r.list, 0, UINT(std::size(constants)), words, 0);
			UINT slot = 1;
			for (const auto& input : inputs)
				setTable(r.list, slot++, input);
			setTable(r.list, slot++, output);
			setUav(r.list, slot++, port.motionMap->GetGPUVirtualAddress());
			if (r.still)
				setUav(r.list, slot++, port.stillUi->GetGPUVirtualAddress());
			dispatch(r.list, x, y, 1);
		};
	// 8x8 threads of 2x2 pixels
	run(MichauBlend(HalfFloats(device.Get()), WholeFrames(*s), r.still).data, constants, (constants[0] + 15) / 16, (constants[1] + 15) / 16);

	// The middle again where there is interface, over what that wrote
	if (r.still && port.centreMade && constants[36] < 2)
	{
		const uint32_t side = MichauCentreSide((*s)[8], (*s)[9]);
		uint32_t middle[std::size(constants)];
		std::ranges::copy(constants, middle);
		middle[30] = MichauCentreFrom((*s)[8], side);
		middle[31] = MichauCentreFrom((*s)[9], side);
		middle[32] = side;
		UavBarrier(r.list);
		run(SharpBlendCentre, middle, side / 16, side / 16);
	}
	return Result::Done;
}
