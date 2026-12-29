// Included inside NetworkPort.cpp, after RecordBlend. "Optical warp in composition" and "Rewritten warp" together, "Cleaner UI" and "Sharper
// motion" on native D3D12, whatever the network runs on: what TunedOptical.inl and TunedWarp.inl do for the Vulkan path, with the same
// kernels as DXIL (shaders/tuned/build_optical_dxil.py). None of the warp's images is stored: a motion map goes in its place, and the
// composition samples the real frames again.
//
// A list of the game's can't wait for the composition before it gets the warp, as the Vulkan path's does. So the warp is only replaced
// once the evaluation before has shown a composition that these kernels do. If the next one isn't after all, XeFG's own warp runs late
// (LateStem): nothing that it reads has changed until the end of the evaluation.
//
// XeFG's textures and buffers are reached through its own descriptors. The dll's own are in the same heap, behind XeFG's: it's created
// with some more than XeFG asked for (NetworkPort::HeapScope), since a list has just one.
struct NativeKernel
{
	Blob blob;
	// A table of the root signature for each binding that is XeFG's, after the constants, and a last one with all of the dll's own, the ones
	// with NativeWrite to be written
	const uint8_t* xefg;
	uint32_t xefgCount;
	const uint8_t* own;
	uint32_t ownCount, words;
	Blob wave32{}; // the same in waves of 32, which RDNA2 takes (Port::wave32)
	const uint8_t* from{}; // which of the numbers it's recorded with are the words, if it takes only the ones it reads
};
constexpr uint8_t NativeWrite = 128;
#include "shaders/tuned/TunedOpticalDxil.h"

// The descriptors of the dll's own images, by the kernels that take them. The ones that go by pairs of real frames are there twice: which
// image is the newer pair's takes turns
constexpr uint32_t NativeMapsAt = 0, NativeCompositionAt = 2, NativeMaskAt = 12, NativeGrowAt = 22, NativeNearAt = 34, NativeLayerAt = 42,
	NativeRawAt = 58, NativeMadeAt = 60, NativeMadeOlderAt = 72, NativeFoundAt = 86, NativeTilesAt = 100, NativeDescriptors = 114;
constexpr uint32_t NativeSets = 4; // of them in a heap: new images take the next one, the GPU may still be using the ones before
// And after all of those, the ones of Cleaner UI by the game's image without interface: that image is another one with each pair of real
// frames, so each takes the next set, which no pair that the GPU still has to run is using
constexpr uint32_t NativeBareCompositionAt = 0, NativeBareFindAt = 6, NativeBareCoarseAt = 12, NativeBareFineAt = 18, NativeBareSpreadAt = 26,
	NativeBareTilesAt = 30, NativeBareDrawnAt = 37, NativeBareShownAt = 41, NativeBareDescriptors = 43, NativeBareSets = 8;
// And the ones of the pass that writes a real frame without interface, once per pair too
constexpr uint32_t NativeCleanDescriptors = 5;
constexpr uint32_t NativeHeapDescriptors = NativeDescriptors * NativeSets + (NativeBareDescriptors + NativeCleanDescriptors) * NativeBareSets;

// Cleaner UI's lists of tiles (shaders/tuned/TunedHudLists.glsl): the compositions' and TunedHudLayer.comp's, and how each starts
enum NativeList : uint32_t { PlainTiles, MaskTiles, LayerTiles, TrialTiles, NativeLists };
constexpr uint32_t NativeListStart[4] = { 64, 0, 1, 0 };

// An image of the dll's own, or the buffer of the lists, which has no format: written by a kernel and then read by others
struct NativeImage
{
	ComPtr<ID3D12Resource> texture;
	DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
	bool read = false;

	D3D12_RESOURCE_STATES ReadState() const
	{
		return format ? D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE
			: D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
	}
};

// What the dll has for an XeFG context, by its descriptor heap
struct Native
{
	ComPtr<ID3D12DescriptorHeap> heap;
	uint32_t first = 0, set = 0; // the dll's descriptors, and which of the sets is in use
	NativeImage maps[2];
	uint32_t mapWidth = 0, mapHeight = 0;
	// Cleaner UI's, as in PipelineState (D3D12OnVk.cpp): 0 and 1 are the ones of two pairs
	NativeImage masks[2], wides[2], ways[2], layers[2], scenes, tiles;
	NativeImage mades[2], madeTiles[2], madeSmalls[2], madeLists; // the real frames without interface that the dll makes
	ComPtr<ID3D12Resource> listsStart; // what the lists' first bytes are before each generated frame
	ComPtr<ID3D12CommandSignature> indirect;
	uint32_t hudWidth = 0, hudHeight = 0;
	uint64_t hudPair = 0;
	uint32_t hudCurrent = 0;
	bool hudRemembered = false; // the last pair went on from the one before
	// And where the game gives an image without interface: the lists, the tiles where it differs from the shown one, of this pair and the one before,
	// what TunedHudBare.comp has counted, where the CPU reads it, and whether the image is of any use
	// And for the interface that goes from one place to another (shaders/tuned/TunedHudSway.comp), the interface of those two pairs in small, and
	// how far each tile's went
	NativeImage lists, bareTiles[2], smalls[2], sways[2];
	ComPtr<ID3D12Resource> bareCounts;
	const uint32_t* bareCounted = nullptr;
	uint32_t tilesX = 0, tilesY = 0; // of those
	uint32_t bareCurrent = 0, bareSet = 0;
	uint64_t barePair = 0;
	TunedMap::BareWatch bareWatch;
	// The real frames that XeFG gets without interface (NetworkPort::CleanFrames): the last pair whose composition put it back by the game's
	// images, 0 once an evaluation starts until its own did, and what it went with
	uint64_t bareRan = 0;
	uint32_t bareRanWith = 0, cleanTurn = 0;
	uint64_t cleanPair = 0; // the last one whose first evaluation went by those frames
	TunedMap::CleanWatch cleanWatch;
	// The warp whose last composition was one that the kernels do, and that composition's HUD mode and debug squares
	ID3D12PipelineState* matched = nullptr;
	uint32_t uiMode = 0, debug = 0;
	bool failed = false, hudFailed = false;
	// Faster splat: only after a warp that went by the motion map, of this grid
	uint32_t grid[2]{}, pixels = 0;
	// Times in a row that XeFG's splat, or its warp, had to run after all. At MostUndone the dll's stops: both would run every frame
	static constexpr uint32_t MostUndone = 8;
	uint32_t undone = 0, late = 0;

	// The composition can go by quads, which Sharper motion inside of it and Cleaner UI need: XeFG doesn't add the HUD's image itself
	bool Quads() const { return !(uiMode >= 2 && uiMode <= 5) && !debug; }
	// Sharper motion's do add it, from the game's image without interface
	bool Hudless() const { return uiMode == TunedMap::AddedInterface && !debug; }
	bool Sharpens() const { return Quads() || Hudless(); }
	// This pair's descriptors of the ones for the game's image, counted from the set in use as the others are
	uint32_t BareAt(uint32_t at) const { return NativeDescriptors * (NativeSets - set) + NativeBareDescriptors * bareSet + at; }
	uint32_t CleanAt() const { return NativeDescriptors * (NativeSets - set) + NativeBareDescriptors * NativeBareSets + NativeCleanDescriptors * (cleanTurn % NativeBareSets); }
	D3D12_GPU_DESCRIPTOR_HANDLE Handle(uint32_t at) const
	{
		return { heap->GetGPUDescriptorHandleForHeapStart().ptr + uint64_t(first + set * NativeDescriptors + at) * port.increment };
	}
};

// By reference in a Recording: never moves. With lock held
auto& natives = *new std::vector<std::unique_ptr<Native>>;

// What can't run because a kernel couldn't be created, not in any of its versions. Without the warps, none of the others can either, and each
// kind of composition is only needed for itself: Quads, by pixels where UI interpolation is off, and Sharper motion's with it on and off. So
// are Cleaner UI's compositions, with Sharper motion and without
enum NativeOption : uint32_t { OwnWarps = 1, OwnSplat = 2, OwnSharper = 4, OwnCleanUi = 8, OwnQuads = 16, OwnPixels = 32, OwnSharperHudless = 64,
	OwnCleanUiSharper = 128, OwnCleanUiQuads = 256, OwnCleanUiBare = 512 };

// What of it leaves Cleaner UI off. Without OwnCleanUiBare, it finds the interface on its own
constexpr uint32_t CleanUiNeeds(bool sharp) { return OwnCleanUi | (sharp ? OwnCleanUiSharper : OwnCleanUiQuads); }

// What of it leaves XeFG's warp and composition running, by the composition that the last evaluation had
uint32_t NativeNeeds(const Native& native, bool sharp)
{
	return OwnWarps | (sharp ? native.Hudless() ? OwnSharperHudless : OwnSharper : native.Quads() ? OwnQuads : OwnPixels);
}

const char* NativeKernelFailed(const uint8_t* blob)
{
	if (std::ranges::none_of(NativeKernels, [&](const auto* kernel) { return kernel->blob.data == blob; }))
		return nullptr;
	const auto among = [&](std::initializer_list<const NativeKernel*> kernels)
		{ return std::ranges::any_of(kernels, [&](const auto* kernel) { return kernel->blob.data == blob; }); };
	if (among({ &NativeSplat, &NativeSplatClear, &NativeMotionMapColumns, &NativeSharpColumns, &NativeSharpColumnsHudless, &NativeSharpColumnsList }))
	{
		port.nativeFailed |= OwnSplat;
		return "Faster splat";
	}
	if (among({ &NativeSharp, &NativeSharpFull }))
	{
		port.nativeFailed |= OwnSharper;
		return "Rewritten warp and Optical warp in composition while Sharper motion is on";
	}
	if (among({ &NativeSharpHudless, &NativeSharpFullHudless }))
	{
		port.nativeFailed |= OwnSharperHudless;
		return "Rewritten warp and Optical warp in composition while Sharper motion is on and UI interpolation off";
	}
	if (among({ &NativeQuads }))
	{
		port.nativeFailed |= OwnQuads;
		return "Rewritten warp and Optical warp in composition while Sharper motion is off";
	}
	if (among({ &NativeMapComposition }))
	{
		port.nativeFailed |= OwnPixels;
		return "Rewritten warp and Optical warp in composition while UI interpolation and Sharper motion are off";
	}
	if (among({ &NativeSharpList, &NativeSharpFullList }))
	{
		port.nativeFailed |= OwnCleanUiSharper;
		return "Cleaner UI while Sharper motion is on";
	}
	if (among({ &NativeQuadsList }))
	{
		port.nativeFailed |= OwnCleanUiQuads;
		return "Cleaner UI while Sharper motion is off";
	}
	if (among({ &NativeHudBare, &NativeHudDrawn, &NativeCleanFrame, &NativeSwayCoarse, &NativeSwayFine, &NativeSwaySpread, &NativeQuadsBare, &NativeQuadsSway }))
	{
		port.nativeFailed |= OwnCleanUiBare;
		return "Cleaner UI by the game's HUDless image";
	}
	if (among({ &NativeHudMask, &NativeHudGrow, &NativeHudNear, &NativeHudLayer, &NativeHudMadeRaw, &NativeHudMade, &NativeHudMadeOlder,
		&NativeHudBareMade, &NativeHudTilesBare, &NativeQuadsMade }))
	{
		port.nativeFailed |= OwnCleanUi;
		return "Cleaner UI";
	}
	port.nativeFailed |= OwnWarps;
	return "Rewritten warp, and what needs it (Optical warp in composition, Faster splat and Cleaner UI)";
}

// In waves of 32 first, where the port has them. The motion map comes in two versions, that read once per
// group or each thread for itself (DIRECT). DIRECT goes first on GPUs that aren't AMD's, which are the ones that the other one is
// measured on, and is the one left for the rest
std::vector<Blob> NativeVersions(const Job& job)
{
	const auto found = std::ranges::find_if(NativeKernels, [&](const auto* kernel) { return kernel->blob.data == job.blob.data; });
	if (found == std::end(NativeKernels))
		return { job.blob };
	std::vector<Blob> versions{ job.blob };
	if (job.wave32 && (*found)->wave32.data)
		versions.insert(versions.begin(), (*found)->wave32);
	for (const auto& [kernel, direct] : { std::pair{ &NativeMotionMap, &NativeMotionMapDirect },
		std::pair{ &NativeMotionMapNormal, &NativeMotionMapNormalDirect }, std::pair{ &NativeMotionMapColumns, &NativeMotionMapColumnsDirect } })
		if (*found == kernel)
		{
			ComPtr<ID3D12DXVKInteropDevice> vkd3d; // which has a compiler of its own
			const bool other = FAILED(job.device->QueryInterface(IID_PPV_ARGS(&vkd3d))) && !WaveMatrix::HasAmdExtension(job.device.Get());
			versions.insert(other ? versions.begin() : versions.end(), direct->blob);
			// Same descriptors and dispatch as the original. Keep both retries if creation fails.
			if (WaveMatrix::GroupedMotionMap(RealVendor::PciIds(job.device.Get())))
			{
				const auto& grouped = kernel == &NativeMotionMap ? NativeMotionMapGrouped :
					kernel == &NativeMotionMapNormal ? NativeMotionMapNormalGrouped : NativeMotionMapColumnsGrouped;
				versions.insert(versions.begin(), grouped.blob);
			}
		}
	return versions;
}

std::string NativeName(const uint8_t* blob)
{
	for (size_t i = 0; i < std::size(NativeKernels); i++)
		if (NativeKernels[i]->blob.data == blob || (NativeKernels[i]->wave32.data && NativeKernels[i]->wave32.data == blob))
			return std::string("the kernel ") + NativeNames[i] + (NativeKernels[i]->blob.data == blob ? "" : " in waves of 32");
	return {};
}

// The DWORDs that a kernel's root signature takes of the 64 that one may have, 0 for a kernel that isn't of this file
uint32_t NativeRootWords(const uint8_t* blob)
{
	for (const auto* kernel : NativeKernels)
		if (kernel->blob.data == blob || (kernel->wave32.data && kernel->wave32.data == blob))
			return kernel->words + kernel->xefgCount + (kernel->ownCount ? 1 : 0);
	return 0;
}

// XeFG's heap that a GPU handle is of, null if the dll has no descriptors there
Native* NativeOf(uint64_t handle)
{
	for (const auto& native : natives)
	{
		const uint64_t start = native->heap->GetGPUDescriptorHandleForHeapStart().ptr;
		if (handle >= start && handle < start + uint64_t(native->first) * port.increment)
			return native.get();
	}
	return nullptr;
}

bool CreateNativeImage(NativeImage& image, uint32_t width, uint32_t height, DXGI_FORMAT format)
{
	const D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_DEFAULT };
	const D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, width, height, 1, 1, format, { 1, 0 },
		D3D12_TEXTURE_LAYOUT_UNKNOWN, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS };
	if (image.texture)
		port.retired.push_back(std::move(image.texture));
	image = { nullptr, format };
	if (FAILED(port.device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
		IID_PPV_ARGS(&image.texture))))
		return false;
	image.texture->SetName(L"dlssg-to-xefg own passes");
	return true;
}

// Where TunedHudBare.comp's counts are in the lists' buffer: after how each one starts, a uint per tile for each and for the pairs' stamps,
// and two rows more
constexpr uint64_t NativeCountsAt(uint32_t tilesX, uint32_t tilesY)
{
	return NativeLists * sizeof(NativeListStart) + (uint64_t(tilesX) * tilesY * (NativeLists + 1) + tilesX * 2) * 4;
}

// A buffer of the lists, and where the CPU reads the counts. The start, and what a dispatch by a list takes, are of any size
bool CreateNativeLists(Native& native, NativeImage& lists, uint32_t tilesX, uint32_t tilesY)
{
	if (!native.listsStart)
	{
		const D3D12_HEAP_PROPERTIES heap{ D3D12_HEAP_TYPE_UPLOAD };
		const D3D12_RESOURCE_DESC desc{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, NativeLists * sizeof(NativeListStart), 1, 1, 1, DXGI_FORMAT_UNKNOWN,
			{ 1, 0 }, D3D12_TEXTURE_LAYOUT_ROW_MAJOR };
		D3D12_INDIRECT_ARGUMENT_DESC argument{ D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH };
		const D3D12_COMMAND_SIGNATURE_DESC signature{ sizeof(D3D12_DISPATCH_ARGUMENTS), 1, &argument };
		ComPtr<ID3D12Resource> start;
		void* mapped = nullptr;
		if (FAILED(port.device->CreateCommandSignature(&signature, nullptr, IID_PPV_ARGS(&native.indirect))) ||
			FAILED(port.device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
				IID_PPV_ARGS(&start))) || FAILED(start->Map(0, nullptr, &mapped)))
			return false;
		for (uint32_t i = 0; i < NativeLists; i++)
			memcpy(static_cast<uint8_t*>(mapped) + i * sizeof(NativeListStart), NativeListStart, sizeof(NativeListStart));
		start->Unmap(0, nullptr);
		native.listsStart = std::move(start);
	}
	if (lists.texture)
		port.retired.push_back(std::move(lists.texture));
	lists = { CreateBuffer(NativeCountsAt(tilesX, tilesY) + TunedMap::BareWatch::Bytes(tilesX, tilesY)) };
	if (&lists == &native.lists)
	{
		// The counters in a resized list start at zero. Don't read the previous grid
		// or let pending copies to its readback buffer affect the new one.
		native.bareWatch = {};
		native.bareCounted = nullptr;
		if (native.bareCounts)
			port.retired.push_back(std::move(native.bareCounts));
		void* mapped = nullptr;
		if (!(native.bareCounts = CreateBuffer(256, D3D12_HEAP_TYPE_READBACK)) || FAILED(native.bareCounts->Map(0, nullptr, &mapped)))
			return false;
		native.bareCounted = static_cast<const uint32_t*>(mapped); // for as long as the buffer
	}
	return lists.texture != nullptr;
}

// The descriptors of a kernel's images, in the order that it has them. images: by binding
void WriteNativeViews(const Native& native, uint32_t at, const NativeKernel& kernel, const std::map<uint32_t, const NativeImage*>& images)
{
	D3D12_CPU_DESCRIPTOR_HANDLE handle = native.heap->GetCPUDescriptorHandleForHeapStart();
	handle.ptr += SIZE_T(native.first + native.set * NativeDescriptors + at) * port.increment;
	for (uint32_t i = 0; i < kernel.ownCount; i++, handle.ptr += port.increment)
	{
		const auto& image = *images.at(kernel.own[i] & ~NativeWrite);
		const bool made = image.format == DXGI_FORMAT_R10G10B10A2_TYPELESS; // written, and read by who writes it, as whole numbers
		const UINT words = image.format ? 0 : UINT(image.texture->GetDesc().Width / 4);
		if (words && (kernel.own[i] & NativeWrite))
		{
			D3D12_UNORDERED_ACCESS_VIEW_DESC view{ DXGI_FORMAT_R32_TYPELESS, D3D12_UAV_DIMENSION_BUFFER };
			view.Buffer = { 0, words, 0, 0, D3D12_BUFFER_UAV_FLAG_RAW };
			port.device->CreateUnorderedAccessView(image.texture.Get(), nullptr, &view, handle);
		}
		else if (words)
		{
			D3D12_SHADER_RESOURCE_VIEW_DESC view{ DXGI_FORMAT_R32_TYPELESS, D3D12_SRV_DIMENSION_BUFFER, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING };
			view.Buffer = { 0, words, 0, D3D12_BUFFER_SRV_FLAG_RAW };
			port.device->CreateShaderResourceView(image.texture.Get(), &view, handle);
		}
		else if (kernel.own[i] & NativeWrite)
		{
			D3D12_UNORDERED_ACCESS_VIEW_DESC view{ made ? DXGI_FORMAT_R32_UINT : image.format, D3D12_UAV_DIMENSION_TEXTURE2D };
			port.device->CreateUnorderedAccessView(image.texture.Get(), nullptr, &view, handle);
		}
		else
		{
			D3D12_SHADER_RESOURCE_VIEW_DESC view{ made ? DXGI_FORMAT_R10G10B10A2_UNORM : image.format, D3D12_SRV_DIMENSION_TEXTURE2D,
				D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING };
			view.Texture2D.MipLevels = 1;
			port.device->CreateShaderResourceView(image.texture.Get(), &view, handle);
		}
	}
}

// The images for an evaluation, created where there are none of its size. hud: Cleaner UI's too, false if there's no memory for them. bare:
// it goes by the game's image without interface, which takes only the tiles and the lists
bool PrepareNativeImages(Native& native, uint32_t cellsX, uint32_t cellsY, uint32_t width, uint32_t height, bool& hud, bool bare)
{
	bool changed = false;
	if (native.mapWidth < cellsX || native.mapHeight < cellsY)
	{
		// In steps, for a game that changes its resolution all the time
		constexpr uint32_t Step = 256;
		native.mapWidth = (std::max)(native.mapWidth, TunedMap::Groups(cellsX, Step) * Step);
		native.mapHeight = (std::max)(native.mapHeight, TunedMap::Groups(cellsY, Step) * Step);
		if (!CreateNativeImage(native.maps[0], native.mapWidth, native.mapHeight, DXGI_FORMAT_R32_UINT) ||
			!CreateNativeImage(native.maps[1], native.mapWidth, native.mapHeight, DXGI_FORMAT_R32G32_UINT))
			return false;
		changed = true;
	}
	hud = hud && !native.hudFailed;
	const bool wanted = hud;
	std::vector<NativeImage*> made;
	// A texel for every pixels x pixels of the output
	const auto create = [&](NativeImage& image, uint32_t pixels, DXGI_FORMAT format)
	{
		made.push_back(&image);
		return CreateNativeImage(image, TunedMap::Groups(width, pixels), TunedMap::Groups(height, pixels), format);
	};
	if (const uint32_t tilesX = TunedMap::Groups(width, 16), tilesY = TunedMap::Groups(height, 16);
		hud && (native.tilesX != tilesX || native.tilesY != tilesY))
	{
		native.hudFailed = !CreateNativeLists(native, native.lists, tilesX, tilesY);
		for (uint32_t i = 0; i < 2; i++)
			native.hudFailed = native.hudFailed || !create(native.bareTiles[i], 16, DXGI_FORMAT_R8G8_UNORM) ||
				!create(native.smalls[i], 4, DXGI_FORMAT_R8_UNORM) || !create(native.sways[i], 16, DXGI_FORMAT_R16G16B16A16_FLOAT);
		native.tilesX = tilesX, native.tilesY = tilesY;
		native.hudPair = native.barePair = 0; // nothing in them yet
		changed = true;
	}
	if (hud && !bare && !native.hudFailed && (native.hudWidth != width || native.hudHeight != height))
	{
		for (uint32_t i = 0; i < 2; i++)
			native.hudFailed = native.hudFailed || !create(native.masks[i], 2, DXGI_FORMAT_R8G8_UNORM) ||
				!create(native.wides[i], 4, DXGI_FORMAT_R8G8_UNORM) || !create(native.ways[i], 16, DXGI_FORMAT_R8G8_UNORM) ||
				!create(native.layers[i], 1, DXGI_FORMAT_R16G16B16A16_FLOAT) || !create(native.mades[i], 1, DXGI_FORMAT_R10G10B10A2_TYPELESS) ||
				!create(native.madeTiles[i], 16, DXGI_FORMAT_R8G8_UNORM) || !create(native.madeSmalls[i], 4, DXGI_FORMAT_R8_UNORM);
		native.hudFailed = native.hudFailed || !create(native.scenes, 1, DXGI_FORMAT_R32_UINT) || !create(native.tiles, 16, DXGI_FORMAT_R8_UNORM) ||
			!CreateNativeLists(native, native.madeLists, native.tilesX, native.tilesY);
		native.hudWidth = width, native.hudHeight = height;
		native.hudPair = 0; // nothing in them yet
		changed = true;
	}
	if (wanted && native.hudFailed)
	{
		Log::Warn("Cleaner UI: no memory for its images");
		hud = false;
		// Nor for the ones that there was, which the GPU hasn't used. The ones of the size before that are left may be in use
		for (auto* image : made)
			image->texture.Reset();
		for (auto* image : { &native.masks[0], &native.masks[1], &native.wides[0], &native.wides[1], &native.ways[0], &native.ways[1],
			&native.layers[0], &native.layers[1], &native.scenes, &native.tiles, &native.lists, &native.bareTiles[0], &native.bareTiles[1],
			&native.smalls[0], &native.smalls[1], &native.sways[0], &native.sways[1], &native.mades[0], &native.mades[1], &native.madeTiles[0],
			&native.madeTiles[1], &native.madeSmalls[0], &native.madeSmalls[1], &native.madeLists })
			if (image->texture)
				port.retired.push_back(std::move(image->texture));
	}
	if (!changed)
		return true;

	native.set = (native.set + 1) % NativeSets;
	const auto* maps = native.maps;
	WriteNativeViews(native, NativeMapsAt, NativeMotionMap, { { 31, &maps[0] }, { 32, &maps[1] } });
	const bool all = native.hudWidth && !native.hudFailed;
	const auto* lists = &native.madeLists;
	for (uint32_t i = 0; i < 2; i++) // the newer pair's
	{
		const uint32_t o = i ^ 1;
		if (!all)
		{
			WriteNativeViews(native, NativeCompositionAt + 5 * i, NativeQuads, { { 27, &maps[0] }, { 28, &maps[1] } });
			continue;
		}
		WriteNativeViews(native, NativeCompositionAt + 5 * i, NativeQuadsMade, { { 27, &maps[0] }, { 28, &maps[1] }, { 32, lists },
			{ 3, &native.mades[o] }, { 4, &native.mades[i] } });
		WriteNativeViews(native, NativeMaskAt + 5 * i, NativeHudMask, { { 8, &native.layers[o] }, { 13, &native.masks[o] },
			{ 14, &native.masks[i] }, { 16, &native.tiles }, { 32, lists } });
		WriteNativeViews(native, NativeGrowAt + 6 * i, NativeHudGrow, { { 8, &native.wides[o] }, { 11, &native.ways[o] },
			{ 13, &native.masks[i] }, { 14, &native.wides[i] }, { 15, &native.tiles }, { 32, lists } });
		WriteNativeViews(native, NativeNearAt + 4 * i, NativeHudNear, { { 11, &native.ways[o] }, { 13, &native.wides[i] },
			{ 16, &native.ways[i] }, { 32, lists } });
		WriteNativeViews(native, NativeLayerAt + 8 * i, NativeHudLayer, { { 8, &native.layers[o] }, { 11, &native.ways[o] },
			{ 13, &native.wides[i] }, { 14, &native.layers[i] }, { 15, &native.masks[i] }, { 16, &native.ways[i] }, { 32, lists },
			{ 33, &native.scenes } });
		WriteNativeViews(native, NativeRawAt + i, NativeHudMadeRaw, { { 14, &native.mades[i] } });
		WriteNativeViews(native, NativeMadeAt + 6 * i, NativeHudMade, { { 9, &native.layers[i] }, { 10, &native.mades[o] },
			{ 14, &native.mades[i] }, { 15, &native.masks[i] }, { 32, lists }, { 33, &native.scenes } });
		WriteNativeViews(native, NativeMadeOlderAt + 7 * i, NativeHudMadeOlder, { { 8, &native.layers[o] }, { 9, &native.layers[i] },
			{ 10, &native.mades[i] }, { 14, &native.mades[o] }, { 15, &native.masks[i] }, { 32, lists }, { 33, &native.scenes } });
		WriteNativeViews(native, NativeFoundAt + 7 * i, NativeHudBareMade, { { 2, &native.ways[i] }, { 3, &native.mades[o] },
			{ 4, &native.mades[i] }, { 11, &native.madeTiles[o] }, { 14, &native.madeTiles[i] }, { 16, &native.madeSmalls[i] }, { 32, lists } });
		WriteNativeViews(native, NativeTilesAt + 7 * i, NativeHudTilesBare, { { 8, &native.madeSmalls[o] }, { 9, &native.madeSmalls[i] },
			{ 13, &native.sways[0] }, { 15, &native.madeTiles[i] }, { 27, &maps[0] }, { 28, &maps[1] }, { 32, lists } });
	}
	return true;
}

// The descriptor of a real frame, to be read
void WriteNativeShown(const Native& native, uint32_t at, ID3D12Resource* image)
{
	D3D12_CPU_DESCRIPTOR_HANDLE handle = native.heap->GetCPUDescriptorHandleForHeapStart();
	handle.ptr += SIZE_T(native.first + native.set * NativeDescriptors + at) * port.increment;
	D3D12_SHADER_RESOURCE_VIEW_DESC view{ TypedFormat(image->GetDesc().Format), D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING };
	view.Texture2D.MipLevels = 1;
	port.device->CreateShaderResourceView(image, &view, handle);
}

// Takes the images to be written, or read by what comes after
void NativeAccess(ID3D12GraphicsCommandList* list, std::initializer_list<NativeImage*> written, std::initializer_list<NativeImage*> read)
{
	std::vector<D3D12_RESOURCE_BARRIER> barriers;
	const auto to = [&](NativeImage& image, bool forRead)
	{
		if (std::exchange(image.read, forRead) == forRead)
			return;
		D3D12_RESOURCE_BARRIER b{ D3D12_RESOURCE_BARRIER_TYPE_TRANSITION };
		b.Transition = { image.texture.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, image.ReadState() };
		if (!forRead)
			std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
		barriers.push_back(b);
	};
	for (auto* image : written)
		to(*image, false);
	for (auto* image : read)
		to(*image, true);
	if (!barriers.empty())
		barrier(list, UINT(barriers.size()), barriers.data());
}

// Cleaner UI by the game's image without interface, for a pair of real frames: its descriptors, in the next set of them. shown: the frames with
// it, if XeFG has got the ones without, and then game is the game's newer image
void WriteNativeBare(Native& native, ID3D12Resource* const (&frames)[2], ID3D12Resource* const (&shown)[2], ID3D12Resource* game)
{
	native.bareSet = (native.bareSet + 1) % NativeBareSets;
	const NativeImage older{ frames[0], frames[0]->GetDesc().Format }, newer{ frames[1], frames[1]->GetDesc().Format };
	if (shown[0])
		for (uint32_t i = 0; i < 2; i++)
			WriteNativeShown(native, native.BareAt(NativeBareShownAt) + i, shown[i]);
	else
		game = frames[1];
	const NativeImage given{ game, game->GetDesc().Format };
	const auto *maps = native.maps, *tiles = native.bareTiles, *smalls = native.smalls, *sways = native.sways, *lists = &native.lists;
	const uint32_t i = native.bareCurrent, o = i ^ 1;
	WriteNativeViews(native, native.BareAt(NativeBareCompositionAt), NativeQuadsSway, { { 27, &maps[0] }, { 28, &maps[1] }, { 32, lists },
		{ 3, &older }, { 4, &newer }, { 13, &sways[0] } });
	WriteNativeViews(native, native.BareAt(NativeBareFindAt), NativeHudBare, { { 3, &older }, { 4, &newer }, { 11, &tiles[o] },
		{ 14, &tiles[i] }, { 16, &smalls[i] }, { 32, lists } });
	WriteNativeViews(native, native.BareAt(NativeBareCoarseAt), NativeSwayCoarse, { { 8, &smalls[o] }, { 9, &smalls[i] }, { 14, &sways[0] },
		{ 27, &maps[0] }, { 28, &maps[1] }, { 32, lists } });
	WriteNativeViews(native, native.BareAt(NativeBareFineAt), NativeSwayFine, { { 3, &older }, { 4, &newer }, { 8, &smalls[o] },
		{ 9, &smalls[i] }, { 13, &sways[0] }, { 14, &sways[1] }, { 15, &tiles[i] }, { 32, lists } });
	WriteNativeViews(native, native.BareAt(NativeBareSpreadAt), NativeSwaySpread, { { 13, &sways[1] }, { 14, &sways[0] }, { 15, &tiles[i] },
		{ 32, lists } });
	WriteNativeViews(native, native.BareAt(NativeBareTilesAt), NativeHudTilesBare, { { 8, &smalls[o] }, { 9, &smalls[i] }, { 13, &sways[0] },
		{ 15, &tiles[i] }, { 27, &maps[0] }, { 28, &maps[1] }, { 32, lists } });
	WriteNativeViews(native, native.BareAt(NativeBareDrawnAt), NativeHudDrawn, { { 27, &maps[0] }, { 28, &maps[1] }, { 32, lists }, { 4, &given } });
}

// What TunedHudBare.comp has counted, and last what TunedMap::CleanWatch goes by, to where the CPU reads it. The lists are left as they were
void CopyNativeCounts(ID3D12GraphicsCommandList* list, const Native& native)
{
	D3D12_RESOURCE_BARRIER b{ D3D12_RESOURCE_BARRIER_TYPE_TRANSITION };
	b.Transition = { native.lists.texture.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
		native.lists.read ? native.lists.ReadState() : D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE };
	barrier(list, 1, &b);
	list->CopyBufferRegion(native.bareCounts.Get(), 0, native.lists.texture.Get(), NativeCountsAt(native.tilesX, native.tilesY),
		TunedMap::BareWatch::Counts * 4);
	list->CopyBufferRegion(native.bareCounts.Get(), TunedMap::BareWatch::Counts * 4, native.lists.texture.Get(),
		NativeCountsAt(native.tilesX, native.tilesY) + TunedMap::BareWatch::Bytes(native.tilesX, native.tilesY) - TunedMap::CleanWatch::Counts * 4, TunedMap::CleanWatch::Counts * 4);
	std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
	barrier(list, 1, &b);
}

// The lists without tiles, to be written
void StartNativeLists(ID3D12GraphicsCommandList* list, const Native& native, NativeImage& lists)
{
	D3D12_RESOURCE_BARRIER b{ D3D12_RESOURCE_BARRIER_TYPE_TRANSITION };
	b.Transition = { lists.texture.Get(), D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
		lists.read ? lists.ReadState() : D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_DEST };
	barrier(list, 1, &b);
	list->CopyBufferRegion(lists.texture.Get(), 0, native.listsStart.Get(), 0, NativeLists * sizeof(NativeListStart));
	b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST, b.Transition.StateAfter = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
	barrier(list, 1, &b);
	lists.read = false;
}

using NativeHandles = std::map<uint32_t, D3D12_GPU_DESCRIPTOR_HANDLE>; // XeFG's descriptors, by a kernel's binding

void SetNative(ID3D12GraphicsCommandList* list, const Native& native, const NativeKernel& kernel, const uint32_t* words,
	const NativeHandles& xefg, uint32_t own, const char* label)
{
	Use(list, K(kernel.blob.data));
	uint32_t read[64];
	for (uint32_t i = 0; kernel.from && i < kernel.words; i++)
		read[i] = words[kernel.from[i]];
	setConstants(list, 0, kernel.words, kernel.from ? read : words, 0);
	UINT table = 1;
	for (uint32_t i = 0; i < kernel.xefgCount; i++)
		setTable(list, table++, xefg.at(kernel.xefg[i]));
	if (kernel.ownCount)
		setTable(list, table, { native.heap->GetGPUDescriptorHandleForHeapStart().ptr +
			uint64_t(native.first + native.set * NativeDescriptors + own) * port.increment });
	if (Profile::open)
		xefgLabel = label;
}

void RecordNative(ID3D12GraphicsCommandList* list, const Native& native, const NativeKernel& kernel, const uint32_t* words,
	const NativeHandles& xefg, uint32_t own, UINT x, UINT y, const char* label)
{
	SetNative(list, native, kernel, words, xefg, own, label);
	dispatch(list, x, y, 1);
}

// Through the tiles of one of the lists
void RecordNative(ID3D12GraphicsCommandList* list, const Native& native, const NativeKernel& kernel, const uint32_t* words,
	const NativeHandles& xefg, uint32_t own, const NativeImage& lists, NativeList tiles, const char* label)
{
	SetNative(list, native, kernel, words, xefg, own, label);
	list->ExecuteIndirect(native.indirect.Get(), 1, lists.texture.Get(), tiles * sizeof(NativeListStart), nullptr, 0);
	if (Profile::open && list == Profile::list)
		Profile::Stamp(list, std::string(label) + " (by tiles)");
}

// What the kernels take of the warp, by the numbers that the compositions and Cleaner UI's passes give it. Empty if there's one missing
NativeHandles NativeSources(const Capture& stem)
{
	NativeHandles handles{ { 17, Descriptor(stem, Srv, 0) }, { 18, Descriptor(stem, Srv, 8) }, { 20, Descriptor(stem, Srv, 2) },
		{ 21, Descriptor(stem, Srv, 3) }, { 29, Descriptor(stem, Srv, 4) }, { 31, Descriptor(stem, Srv, 6) } };
	return std::ranges::any_of(handles, [](const auto& h) { return !h.second.ptr; }) ? NativeHandles{} : handles;
}

// The composition's root constants, without XeFG's own. The jitter is a warp's own business
void NativeWords(const Capture& stem, uint32_t (&w)[51])
{
	std::copy_n(Constants(stem, 6)->data(), 51, w);
	if (stem.shader->layer == Layer::Stem) // XeFG's doesn't use it either: a cell is a pixel
		w[22] = w[23] = 0;
}

const NativeKernel& NativeSharper(bool full, bool columns, bool hudless)
{
	if (hudless)
		return full ? NativeSharpFullHudless : columns ? NativeSharpColumnsHudless : NativeSharpHudless;
	return full ? NativeSharpFull : columns ? NativeSharpColumns : NativeSharp;
}

// The composition of the whole image, for the kind of the last evaluation's
const NativeKernel& NativeComposition(const Native& native, bool sharp, bool full, bool columns)
{
	return sharp ? NativeSharper(full, columns, native.Hudless()) : native.Quads() ? NativeQuads : NativeMapComposition;
}

// The composition of the tiles without interface, where there's Cleaner UI
const NativeKernel& NativePlain(bool sharp, bool full, bool columns)
{
	return !sharp ? NativeQuadsList : full ? NativeSharpFullList : columns ? NativeSharpColumnsList : NativeSharpList;
}

bool TenBits(const Shader& stem) { return stem.known->size == 42068 || stem.known->size == 38888; }

// Zeros from a cell of the splat on, up to the end of the one by columns, which has a cell more per row
void ClearNativeSplat(ID3D12GraphicsCommandList* list, Native& native, D3D12_GPU_DESCRIPTOR_HANDLE target, uint32_t width, uint32_t height,
	bool all)
{
	const uint32_t first = all ? 0 : width * height / 2, elements[]{ first, TunedMap::Groups((width + 1) * height, 2) - first };
	const uint32_t count = TunedMap::Groups(elements[1], 64), rows = TunedMap::Groups(count, 32768);
	RecordNative(list, native, NativeSplatClear, elements, { { 2, target } }, 0, (std::min)(count, 32768u), rows, "own splat, cleared");
	UavBarrier(list);
}

// "Faster splat": XeFG's motion vector splat with half the writes, in its own buffer, which it has just cleared. Only the motion map and
// the sharper composition know how to read it, so XeFG's runs after all if the warp isn't the dll's (UndoNativeSplat). Not for motion
// vectors of the output's size, for which the buffer has no room. False: XeFG's has to run
bool RecordNativeSplat(Recording& r, const Capture& splat)
{
	const NativeHandles handles{ { 0, Descriptor(splat, Srv, 0) }, { 1, Descriptor(splat, Srv, 1) }, { 2, Descriptor(splat, Uav, 0) } };
	auto* native = NativeOf(handles.at(2).ptr);
	if (native && !Plugin::options.columnSplat)
		native->undone = 0; // turned on again, it tries again
	const auto* c = Constants(splat);
	ComPtr<ID3D12Device> device;
	if (port.nativeFailed & (OwnWarps | OwnSplat) || !Plugin::options.columnSplat || !c || c->size() < NativeSplat.words || FAILED(r.list->GetDevice(IID_PPV_ARGS(&device))) ||
		!Prepare(device.Get()))
		return false;
	const uint32_t* w = c->data();
	// The sharp blend in a pass of its own reads XeFG's splat (RecordNativeStem)
	if (!native || native->failed || !native->matched || port.nativeFailed & NativeNeeds(*native, r.sharp) || native->undone >= Native::MostUndone || (r.sharp && !native->Sharpens()) || w[0] != native->grid[0] || w[1] != native->grid[1] ||
		w[2] != w[0] || w[3] != w[1] || (w[0] + 1) * w[1] > native->pixels || splat.groups[0] < TunedMap::Groups(w[0], 8) ||
		splat.groups[1] < TunedMap::Groups(w[1], 8) || splat.groups[2] != 1 || !handles.at(0).ptr || !handles.at(1).ptr)
		return false;
	// All that RecordNativeStem asks for after it, or each frame until they are created would undo it
	const auto& composition = NativeComposition(*native, r.sharp, false, true);
	std::vector<Blob> kernels{ NativeSplat.blob, NativeSplatClear.blob, NativeMotionMapColumns.blob, composition.blob };
	if (r.sharp && !native->Hudless() && r.uiPair && !(port.nativeFailed & CleanUiNeeds(true)))
		kernels.push_back(NativeSharpColumnsList.blob);
	if (!Ready(device.Get(), kernels) || port.failed)
		return false;
	ClearNativeSplat(r.list, *native, handles.at(2), w[0], w[1], false);
	RecordNative(r.list, *native, NativeSplat, w, handles, 0, TunedMap::Groups(w[0], 16), TunedMap::Groups(w[1], 8), "own splat");
	r.ownSplat = splat;
	Plugin::options.columnSplatActive = true;
	r.splatBarriers.clear();
	r.after = &r.splatBarriers;
	static std::atomic_bool logged = false;
	if (!logged.exchange(true))
		Log::Info("Faster splat: active on D3D12, a grid of {}x{}", w[0], w[1]);
	return true;
}

// XeFG's barriers after a pass, or back to how it had things before them
void NativeBarriers(ID3D12GraphicsCommandList* list, std::vector<D3D12_RESOURCE_BARRIER> barriers, bool back)
{
	if (back)
		std::ranges::reverse(barriers); // the last one of a resource is the first to undo
	for (auto& b : barriers)
		if (back && b.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION)
			std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
	if (!barriers.empty())
		barrier(list, UINT(barriers.size()), barriers.data());
}

// Something else than the dll's kernels needs what XeFG's splat leaves
void UndoNativeSplat(Recording& r)
{
	if (!r.ownSplat.shader)
		return;
	const Capture splat = std::exchange(r.ownSplat, {});
	Plugin::options.columnSplatActive = false;
	const auto target = Descriptor(splat, Uav, 0);
	auto* native = NativeOf(target.ptr);
	native->grid[0] = 0; // not again until the dll's warp has run
	if (++native->undone == Native::MostUndone)
		Log::Warn("Faster splat: XeFG's had to run after all {} times in a row, off until it's turned on again", Native::MostUndone);
	const uint32_t* w = Constants(splat)->data();
	NativeBarriers(r.list, r.splatBarriers, true);
	UavBarrier(r.list);
	ClearNativeSplat(r.list, *native, target, w[0], w[1], true);
	Apply(r.list, splat.rootSignature, splat.pso, splat.args);
	if (Profile::open)
		xefgLabel = Profile::XeFGLabel(splat.pso, splat.shader) + " (XeFG's, late)";
	dispatch(r.list, splat.groups[0], splat.groups[1], splat.groups[2]);
	NativeBarriers(r.list, r.splatBarriers, false);
	// XeFG's state as it left it
	Apply(r.list, r.rootSignature, r.pso, r.args);
}

// XeFG's warp by the motion map, instead of its own. False: XeFG's has to run
bool RecordNativeStem(Recording& r)
{
	const Capture& stem = r.stem;
	const auto* c = Constants(stem, 6);
	ComPtr<ID3D12Device> device;
	if (port.nativeFailed & OwnWarps || !c || c->size() != 51 || !TunedMap::KnownWarp(c->data(), stem.groups[0], stem.groups[1]) || stem.groups[2] != 1 ||
		FAILED(r.list->GetDevice(IID_PPV_ARGS(&device))) || !Prepare(device.Get()))
		return false;
	const bool full = stem.shader->layer == Layer::Stem;
	const auto flow = Descriptor(stem, Srv, 0);
	auto* native = NativeOf(flow.ptr);
	// Sharper motion with the debug squares is upstream's own pass, from XeFG's warps
	const bool quads = native && native->Quads();
	if (!native || native->failed || native->matched != stem.pso || port.nativeFailed & NativeNeeds(*native, r.sharp) || !TunedMap::KnownMap(c->data(), full) || (r.sharp && !native->Sharpens()))
		return false;

	const bool normal = stem.shader->known->hash == 0xeb22e9f2b50412ad || stem.shader->known->hash == 0x34de9edabd9d6241;
	uint32_t w[51];
	NativeWords(stem, w);
	const bool columns = r.ownSplat.shader;
	if (columns && (w[16] != (*Constants(r.ownSplat))[0] || w[17] != (*Constants(r.ownSplat))[1]))
		return false;
	const auto& mapKernel = full ? NativeMotionMapFull : normal ? NativeMotionMapNormal : columns ? NativeMotionMapColumns : NativeMotionMap;
	const auto& warpKernel = w[48] == 1 ? NativeWarpMapHdr : NativeWarpMap;
	bool hud = r.uiPair && quads && !(port.nativeFailed & CleanUiNeeds(r.sharp));
	const auto& composition = NativeComposition(*native, r.sharp, full, columns);
	if (!Ready(device.Get(), { mapKernel.blob, warpKernel.blob, composition.blob }) || port.failed)
		return false;
	if (hud)
		hud = Ready(device.Get(), { NativeHudMask.blob, NativeHudGrow.blob, NativeHudNear.blob, NativeHudLayer.blob, NativeHudMadeRaw.blob,
			NativeHudMade.blob, NativeHudMadeOlder.blob, NativeHudBareMade.blob, NativeHudTilesBare.blob, NativeQuadsMade.blob,
			NativePlain(r.sharp, full, columns).blob }) && !port.failed;
	// By the game's image without interface, or only a look at it if it hasn't been of use
	const auto whole = [&](ID3D12Resource* image)
	{
		const auto desc = image->GetDesc();
		return desc.Width == w[38] && desc.Height == w[39];
	};
	bool bare = hud && r.uiBare[0] && whole(r.uiBare[0]) && whole(r.uiBare[1]) && !(port.nativeFailed & OwnCleanUiBare);
	if (bare && !Ready(device.Get(), { NativeHudBare.blob, NativeHudDrawn.blob, NativeCleanFrame.blob, NativeSwayCoarse.blob, NativeSwayFine.blob, NativeSwaySpread.blob,
		NativeQuadsBare.blob, NativeQuadsSway.blob }))
		hud = bare = false; // while they're created, not the other way for a few pairs, whose images take a lot more memory
	const bool only = Plugin::hudlessNvngx; // by it or not at all
	bool look = false;
	if (bare)
	{
		auto& watch = native->bareWatch;
		// PrepareNativeImages replaces the watch and its counters on a resize. Let it
		// allocate the new grid even if the previous resolution was rejected.
		if (native->bareCounted && native->tilesX == TunedMap::Groups(w[38], 16) && native->tilesY == TunedMap::Groups(w[39], 16))
		{
			if (native->barePair != r.uiPair && watch.Pair(native->bareCounted, native->tilesX * native->tilesY,
				Plugin::hudlessColors == Plugin::HudlessColors::Matched, only, r.uiPair))
				Plugin::CleanUiImage(watch);
			Plugin::CleanUiPairs(watch);
			bare = watch.use || (only && watch.look) || r.uiShown[0], look = watch.look; // what XeFG makes of the ones without needs it back
		}
	}
	hud = hud && (bare || !only);

	NativeHandles sources = NativeSources(stem);
	const NativeHandles mapHandles{ { 4, Descriptor(stem, Srv, 4) }, { 5, Descriptor(stem, Srv, full ? 4 : 5) }, { 8, Descriptor(stem, Srv, 8) } };
	constexpr auto Cbv = D3D12_DESCRIPTOR_RANGE_TYPE_CBV;
	const NativeHandles warpHandles{ { 0, flow }, { 2, Descriptor(stem, Srv, 2) }, { 3, Descriptor(stem, Srv, 3) }, { 4, Descriptor(stem, Srv, 4) },
		{ 6, Descriptor(stem, Srv, 6) }, { 20, Descriptor(stem, Uav, 0) }, { 41, Descriptor(stem, Cbv, 2) }, { 42, Descriptor(stem, Cbv, 3) },
		{ 43, Descriptor(stem, Cbv, 4) } };
	const auto missing = [](const NativeHandles& handles) { return std::ranges::any_of(handles, [](const auto& h) { return !h.second.ptr; }); };
	const uint32_t width = w[38], height = w[39], cellsX = w[12] + 2, cellsY = w[13] + 2;
	if (sources.empty() || missing(mapHandles) || missing(warpHandles) || !PrepareNativeImages(*native, cellsX, cellsY, width, height, hud, bare))
	{
		native->failed = true;
		Log::Warn("Rewritten warp: XeFG's passes weren't as expected, or no memory for the motion map. XeFG's own run");
		return false;
	}

	// Cleaner UI's passes, as in CommandList::OpticalDispatch: the tiles where the game's image without interface differs, or the mask, the
	// interface apart from the scene and the frames without it, with the first generated frame of a pair, and the lists of tiles with each one
	bare = bare && hud, look = look && hud;
	const bool finds = (bare || look) && native->barePair != r.uiPair, pair = hud && !bare && native->hudPair != r.uiPair;
	const bool raws = pair && !(native->hudPair && native->hudPair + 1 == r.uiPair); // the older frame isn't one made with the pair right before
	uint32_t pass[TunedMap::CompositionWords]{}, bareTurn = 0; // the number that the look at the game's image has in place of pass's first
	if (hud)
	{
		TunedMap::CompositionNumbers(w, pass);
		pass[12] = width, pass[13] = height; // the composition's own, which isn't here yet
		pass[31] = uint32_t(r.uiPair % 255) + 1; // the pair's stamp, and whether there's a mask of the pair before
		if (pair)
		{
			native->hudRemembered = TunedMap::Remembered(native->hudPair, r.uiPair);
			if (native->hudRemembered)
				pass[31] += 256;
			Plugin::CleanUiPair(native->hudRemembered);
			native->hudCurrent ^= 1, native->hudPair = r.uiPair;
		}
		if (bare && native->barePair + 1 == r.uiPair) // there are the tiles of the pair right before
			pass[31] += 256;
		if (finds)
		{
			native->bareCurrent ^= 1, native->barePair = r.uiPair;
			WriteNativeBare(*native, r.uiBare, r.uiShown, r.uiGame);
		}
		if (bare && r.uiShown[0])
			sources[20] = native->Handle(native->BareAt(NativeBareShownAt)), sources[21] = native->Handle(native->BareAt(NativeBareShownAt + 1));
		// Which of its two counts of a pair TunedHudBare.comp writes and TunedHudTiles.comp reads: the image of its tiles' number
		bareTurn = 2 * native->bareCurrent;
		pass[0] = bare ? bareTurn : 2 * native->hudCurrent;
		// Whether that one lists the tiles whose interface moves, v11.7's passes had a list there; the other counts, once per pair; and whether
		// the image is known to be of use, as the ones made here are. And whether XeFG has got the frames without interface
		pass[1] = !bare ? 4 : 1 | (finds ? 2 : 0) | (r.uiShown[0] ? 12 : native->bareWatch.known ? 4 : 0);
	}
	auto& n = *native;
	const uint32_t i = n.hudCurrent, o = i ^ 1, tilesX = TunedMap::Groups(width, 16), tilesY = TunedMap::Groups(height, 16);
	uint32_t numbers[TunedMap::WarpWords];
	TunedMap::WarpNumbers(w, numbers);

	auto& lists = bare ? n.lists : n.madeLists;
	NativeAccess(r.list, { &n.maps[0], &n.maps[1] }, {});
	if (hud)
		StartNativeLists(r.list, n, lists);
	if (pair)
		NativeAccess(r.list, { &n.masks[i], &n.tiles, &n.mades[i], raws ? &n.mades[o] : &n.mades[i] }, { &n.masks[o], &n.layers[o] });
	auto &bareTiles = n.bareTiles[n.bareCurrent], &bareSmall = n.smalls[n.bareCurrent];
	if (finds)
		NativeAccess(r.list, { &bareTiles, &bareSmall, &n.lists }, { &n.bareTiles[n.bareCurrent ^ 1], &n.smalls[n.bareCurrent ^ 1] });
	RecordNative(r.list, n, mapKernel, w, mapHandles, NativeMapsAt, TunedMap::Groups(cellsX, 16), TunedMap::Groups(cellsY, 16), "own motion map");
	if (finds)
	{
		uint32_t words[TunedMap::CompositionWords];
		std::ranges::copy(pass, words);
		words[0] = bareTurn, words[1] = bare ? pass[1] : 0;
		RecordNative(r.list, n, NativeHudBare, words, sources, n.BareAt(NativeBareFindAt), tilesX, tilesY, "own UI by HUDless");
	}
	if (pair)
	{
		RecordNative(r.list, n, NativeHudMask, pass, sources, NativeMaskAt + 5 * i, tilesX, tilesY, "own UI mask");
		RecordNative(r.list, n, NativeHudMadeRaw, pass, sources, NativeRawAt + i, TunedMap::Groups(width, 8), TunedMap::Groups(height, 8),
			"own UI frame");
		if (raws)
			RecordNative(r.list, n, NativeHudMadeRaw, pass, { { 21, sources.at(20) } }, NativeRawAt + o, TunedMap::Groups(width, 8),
				TunedMap::Groups(height, 8), "own UI frame, older");
		NativeAccess(r.list, { &n.wides[i] }, { &n.maps[0], &n.maps[1], &n.masks[i], &n.tiles, &n.wides[o], &n.ways[o], &lists });
	}
	else
		NativeAccess(r.list, {}, { &n.maps[0], &n.maps[1] });
	if (finds)
	{
		NativeAccess(r.list, {}, { &bareTiles, &bareSmall });
		CopyNativeCounts(r.list, n);
	}
	const bool sways = finds && bare;
	if (sways)
	{
		// How far the interface that moves went: the first two by the list, the third for each tile
		NativeAccess(r.list, { &n.sways[0] }, { &lists });
		RecordNative(r.list, n, NativeSwayCoarse, pass, sources, n.BareAt(NativeBareCoarseAt), lists, TrialTiles, "own UI sway");
	}
	RecordNative(r.list, n, warpKernel, numbers, warpHandles, NativeCompositionAt, stem.groups[0], stem.groups[1], "own warp");
	if (pair)
	{
		RecordNative(r.list, n, NativeHudGrow, pass, sources, NativeGrowAt + 6 * i, TunedMap::Groups(width, 32), TunedMap::Groups(height, 32),
			"own UI surroundings");
		NativeAccess(r.list, { &n.ways[i], &lists }, { &n.wides[i] });
		RecordNative(r.list, n, NativeHudNear, pass, sources, NativeNearAt + 4 * i, TunedMap::Groups(tilesX, 8), TunedMap::Groups(tilesY, 8),
			"own UI trials");
		NativeAccess(r.list, { &n.layers[i] }, { &lists });
		UavBarrier(r.list); // the scenes, always written: from the last pair's to this one's. And the ways
		RecordNative(r.list, n, NativeHudLayer, pass, sources, NativeLayerAt + 8 * i, lists, TrialTiles, "own UI layer");
		// The interface off the newer frame, and then off the older one by what is known now
		NativeAccess(r.list, {}, { &n.layers[i], &n.ways[i], &n.mades[o] });
		UavBarrier(r.list); // the scenes, and the newer frame
		RecordNative(r.list, n, NativeHudMade, pass, sources, NativeMadeAt + 6 * i, lists, TrialTiles, "own UI off the frame");
		NativeAccess(r.list, {}, { &n.mades[i] });
		if (n.hudRemembered)
		{
			NativeAccess(r.list, { &n.mades[o] }, {});
			RecordNative(r.list, n, NativeHudMadeOlder, pass, sources, NativeMadeOlderAt + 7 * i, lists, TrialTiles, "own UI off the older frame");
		}
		NativeAccess(r.list, { &lists, &n.madeTiles[i], &n.madeSmalls[i] }, { &n.mades[o], &n.madeTiles[o] });
		RecordNative(r.list, n, NativeHudBareMade, pass, sources, NativeFoundAt + 7 * i, tilesX, tilesY, "own UI by the frames without it");
		NativeAccess(r.list, {}, { &lists, &n.madeTiles[i], &n.madeSmalls[i] });
	}
	if (sways)
	{
		NativeAccess(r.list, { &n.sways[1] }, { &n.sways[0] });
		RecordNative(r.list, n, NativeSwayFine, pass, sources, n.BareAt(NativeBareFineAt), lists, TrialTiles, "own UI sway, fine");
		NativeAccess(r.list, { &n.sways[0] }, { &n.sways[1] });
		RecordNative(r.list, n, NativeSwaySpread, pass, sources, n.BareAt(NativeBareSpreadAt), TunedMap::Groups(tilesX, 8),
			TunedMap::Groups(tilesY, 8), "own UI sway, around");
	}
	if (hud)
	{
		auto& smallNow = bare ? n.smalls[n.bareCurrent ^ 1] : n.madeSmalls[o];
		NativeAccess(r.list, { &lists }, { &n.sways[0], &smallNow });
		RecordNative(r.list, n, NativeHudTilesBare, pass, sources, bare ? n.BareAt(NativeBareTilesAt) : NativeTilesAt + 7 * i,
			TunedMap::Groups(tilesX, 8), TunedMap::Groups(tilesY, 8), "own UI tiles");
		// What the game draws in both images, for the next real frame without interface. It writes words of the buffer that no other reads now
		if (sways)
			RecordNative(r.list, n, NativeHudDrawn, pass, sources, n.BareAt(NativeBareDrawnAt), tilesX, TunedMap::Groups(tilesY, 4), "own UI drawn in both");
		NativeAccess(r.list, {}, { &lists });
	}
	r.native = native;
	r.nativeHud = hud;
	r.nativeBare = bare;
	r.stemBarriers.clear();
	r.after = &r.stemBarriers;
	n.grid[0] = w[16], n.grid[1] = w[17], n.pixels = width * height;
	return true;
}

// What else the passes that put the interface back go with. Right after a change, their kernels may not be there
uint32_t NativeWith(const Recording& r)
{
	return (r.sharp ? 1 : 0) | (Plugin::options.columnSplat ? 2 : 0);
}

// The one that Cleaner UI ran last with for the XeFG context of a pair, by the game's images
Native* NativeRan(uint64_t uiPair)
{
	const auto found = std::ranges::find_if(natives, [&](const auto& n) { return n->bareRan && n->bareRan >> 32 == uiPair >> 32; });
	return found == natives.end() ? nullptr : found->get();
}

// NetworkPort::CleanFrameWanted. With lock held
bool WantsClean(Native& n, uint64_t uiPair, uint32_t width, uint32_t height)
{
	return !n.failed && !n.hudFailed && !port.failed && !(port.nativeFailed & OwnCleanUiBare) && n.bareCounted && n.bareWatch.known &&
		n.bareWatch.use && n.tilesX == TunedMap::Groups(width, 16) && n.tilesY == TunedMap::Groups(height, 16) &&
		(n.bareRan == uiPair || TunedMap::Remembered(n.bareRan, uiPair)) &&
		n.cleanWatch.Goes(n.bareCounted + TunedMap::BareWatch::Counts, uiPair, n.tilesX * n.tilesY);
}

// NetworkPort::CleanFrames, before XeFG records anything: the newer frame, by what the pairs before found that the game draws in both images
void CleanNative(Recording& r, NetworkPort::CleanFrames& frames)
{
	frames.goes = false;
	auto* found = NativeRan(r.uiPair);
	if (!found)
		return;
	auto& n = *found;
	const auto desc = frames.shown[1]->GetDesc();
	const uint32_t width = uint32_t(desc.Width), height = desc.Height;
	const bool wanted = WantsClean(n, r.uiPair, width, height), same = n.bareRanWith == NativeWith(r), ran = n.bareRan == r.uiPair;
	n.bareRan = 0; // until this one's composition
	if (!wanted || !(frames.first || ran) || !frames.clean[1])
		return;
	if (frames.first)
	{
		n.cleanTurn++;
		const NativeImage target{ frames.clean[1], desc.Format }, older{ frames.shown[0], frames.shown[0]->GetDesc().Format },
			newer{ frames.shown[1], desc.Format }, game{ r.uiBare[1], r.uiBare[1]->GetDesc().Format };
		WriteNativeViews(n, n.CleanAt(), NativeCleanFrame, { { 20, &older }, { 21, &newer }, { 4, &game }, { 14, &target }, { 32, &n.lists } });
		D3D12_RESOURCE_BARRIER b{ D3D12_RESOURCE_BARRIER_TYPE_TRANSITION };
		b.Transition = { frames.clean[1], D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
			D3D12_RESOURCE_STATE_UNORDERED_ACCESS };
		barrier(r.list, 1, &b);
		NativeAccess(r.list, { &n.lists }, {});
		UavBarrier(r.list);
		ID3D12DescriptorHeap* heaps[] = { n.heap.Get() };
		r.list->SetDescriptorHeaps(1, heaps);
		uint32_t words[TunedMap::CompositionWords]{};
		words[0] = n.cleanTurn, words[1] = 3, words[12] = width, words[13] = height;
		RecordNative(r.list, n, NativeCleanFrame, words, {}, n.CleanAt(), TunedMap::Groups(n.tilesX, 8), TunedMap::Groups(n.tilesY, 8), "own clean frame, counted");
		UavBarrier(r.list);
		words[1] = 2;
		RecordNative(r.list, n, NativeCleanFrame, words, {}, n.CleanAt(), TunedMap::Groups(width, 8), TunedMap::Groups(height, 8), "own clean frame");
		std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
		barrier(r.list, 1, &b);
		UavBarrier(r.list);
		frames.written = true;
	}
	if (!same || !frames.clean[0] || !(frames.first || n.cleanPair == r.uiPair))
		return;
	n.cleanPair = r.uiPair;
	static std::atomic_bool logged = false;
	if (!logged.exchange(true))
		Log::Info("Cleaner UI: XeFG gets the real frames without interface");
	frames.goes = true;
	r.uiGame = r.uiBare[1];
	for (uint32_t i = 0; i < 2; i++)
		r.uiShown[i] = frames.shown[i], r.uiBare[i] = frames.clean[i];
}

// XeFG got those and something else than the passes that put the interface back ran, so this generated frame has none
void CleanMissed(const Recording& r)
{
	for (const auto& n : natives)
		n->cleanWatch.Stop(r.uiPair);
	static uint32_t times = 0;
	if (std::has_single_bit(++times))
		Log::Warn("Cleaner UI: a generated frame was left without interface, {} so far. XeFG gets the shown frames for a while", times);
}

// Whether the composition is one that the kernels do, after that warp
bool KnownNativeBlend(const Capture& stem, const Capture& blend)
{
	// Without a warp when XeFG's isn't one of the known ones, of another version of its dll
	const auto* s = stem.shader ? Constants(stem, 6) : nullptr;
	const auto* b = Constants(blend);
	if (!s || !b || s->size() != 51 || b->size() != 18)
		return false;
	const uint32_t width = (*s)[38], height = (*s)[39];
	return blend.shader->separate == TenBits(*stem.shader) && !(*b)[8] && !(*b)[9] && (*b)[12] == width && (*b)[13] == height &&
		blend.groups[0] == TunedMap::Groups(width, 8) && blend.groups[1] == TunedMap::Groups(height, 8) && blend.groups[2] == 1;
}

// XeFG's composition, after RecordNativeStem. False: XeFG's has to run, with its warp (LateStem)
bool RecordNativeBlend(Recording& r, const Capture& blend)
{
	if (!KnownNativeBlend(r.stem, blend))
		return false;
	const auto& b = *Constants(blend);
	const bool hudless = r.sharp && b[14] == TunedMap::AddedInterface && !b[15], full = r.stem.shader->layer == Layer::Stem;
	const bool quads = hudless || (!(b[14] >= 2 && b[14] <= 5) && !b[15]);
	const bool hud = quads && !hudless && r.nativeHud;
	// The warp had only the kernel for the last composition's mode created
	if (r.sharp ? !quads || hudless != r.native->Hudless() : quads != r.native->Quads())
		return false;
	NativeHandles handles = NativeSources(r.stem);
	for (UINT reg : { 0u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u })
		handles[reg] = Descriptor(blend, Srv, reg);
	handles[14] = Descriptor(blend, Uav, 0);
	if (std::ranges::any_of(handles, [](const auto& h) { return !h.second.ptr; }))
		return false;

	uint32_t w[51], pc[TunedMap::CompositionWords]{};
	NativeWords(r.stem, w);
	std::copy_n(b.data(), 18, pc);
	TunedMap::CompositionNumbers(w, pc);
	if (r.sharp)
	{
		pc[18] = w[16] + (r.ownSplat.shader ? 1 : 0); // the splat's rows, and how many
		pc[19] = w[17];
		if (full)
			std::copy_n(Constants(r.stem, 6)->data() + 22, 2, pc + 16);
	}
	const uint32_t at = NativeCompositionAt + 5 * r.native->hudCurrent, width = w[38], height = w[39];
	const uint32_t tilesX = TunedMap::Groups(width, 16), tilesY = TunedMap::Groups(height, 16);
	if (hud)
	{
		// A tile is of one of them: at the same time
		const auto& lists = r.nativeBare ? r.native->lists : r.native->madeLists;
		const uint32_t own = r.nativeBare ? r.native->BareAt(NativeBareCompositionAt) : at;
		RecordNative(r.list, *r.native, NativePlain(r.sharp, full, r.ownSplat.shader), pc, handles, own, lists, PlainTiles, "own composition");
		if (r.nativeBare && r.uiShown[0])
			for (UINT reg : { 11u, 12u, 20u, 21u })
				handles[reg] = r.native->Handle(r.native->BareAt(NativeBareShownAt) + (reg == 12 || reg == 21));
		RecordNative(r.list, *r.native, r.nativeBare ? NativeQuadsBare : NativeQuadsMade, pc, handles, own, lists, LayerTiles,
			r.nativeBare ? "own composition by HUDless" : "own composition by the frames without UI");
		if (r.nativeBare)
			RecordNative(r.list, *r.native, NativeQuadsSway, pc, handles, own, lists, MaskTiles, "own composition by HUDless, swaying");
	}
	else
		RecordNative(r.list, *r.native, !quads ? NativeMapComposition : r.sharp ? NativeSharper(full, r.ownSplat.shader, hudless) : NativeQuads, pc,
			handles, at, quads ? tilesX : blend.groups[0], quads ? tilesY : blend.groups[1], "own composition");

	r.uiDone = hud && r.nativeBare;
	r.native->bareRan = r.uiDone ? r.uiPair : 0, r.native->bareRanWith = NativeWith(r);
	Plugin::options.opticalActive = true;
	Plugin::options.fastWarpActive = 2;
	Plugin::options.sharpActive = r.sharp ? 2 : 0;
	Plugin::CleanUiRuns(!hud ? Plugin::CleanUiWaits() : r.nativeBare ? (r.native->bareWatch.known ? 2 : 3) : r.native->hudRemembered); // without, all of the tiles are plain
	static std::atomic_bool logged = false, hudLogged = false, bareLogged = false;
	if (!logged.exchange(true))
		Log::Info("Rewritten warp: active on D3D12, no warp stored, {}x{} {}, motion vectors {}x{}, composition by {} (HUD mode {}, debug {})",
			width, height, blend.shader->separate ? "RGB10" : "8-bit", w[12], w[13], quads ? "quads" : "pixels", b[14], b[15]);
	if (hud && !(r.nativeBare ? bareLogged : hudLogged).exchange(true))
		Log::Info("Cleaner UI: active on D3D12, in the composition{}", r.nativeBare ? ", by the game's HUDless image" : "");
	return true;
}

// XeFG's own warp, after all: its images go back to be written, as XeFG's barriers after it left them, and then forth
void LateStem(Recording& r)
{
	if (++r.native->late == Native::MostUndone)
	{
		r.native->failed = true;
		Log::Warn("Rewritten warp: XeFG's composition wasn't as expected {} times in a row, XeFG's own passes run from now on",
			Native::MostUndone);
	}
	else if (r.native->late == 1)
		Log::Warn("Rewritten warp: XeFG's composition wasn't as expected, XeFG's own passes run");
	NativeBarriers(r.list, r.stemBarriers, true); // recorded after the splat's
	UndoNativeSplat(r);
	Apply(r.list, r.stem.rootSignature, r.stem.pso, r.stem.args);
	if (Profile::open)
		xefgLabel = Profile::XeFGLabel(r.stem.pso, r.stem.shader) + " (XeFG's, late)";
	dispatch(r.list, r.stem.groups[0], r.stem.groups[1], r.stem.groups[2]);
	NativeBarriers(r.list, r.stemBarriers, false);
	r.native->matched = nullptr;
	r.native = nullptr;
	r.nativeHud = r.nativeBare = false;
	// XeFG's state as it left it
	Apply(r.list, r.rootSignature, r.pso, r.args);
}

// Why XeFG's warp and composition run while the options for the dll's are on, for the log
std::string NativeReason(const Recording& r, const Capture& composition)
{
	const auto* s = r.stem.shader ? Constants(r.stem, 6) : nullptr;
	const auto* b = Constants(composition);
	if (port.nativeFailed & OwnWarps || port.failed)
		return "a kernel couldn't be created";
	if (!s || !b || s->size() != 51 || b->size() != 18)
		return "XeFG uses a warp or a composition that this build doesn't know";
	const auto& w = *s;
	if (!TunedMap::KnownWarp(w.data(), r.stem.groups[0], r.stem.groups[1]) || !KnownNativeBlend(r.stem, composition))
		return std::format("a frame of {}x{}, a composition of {}x{} from {} {} in {}, a warp for {}", w[38], w[39], (*b)[12], (*b)[13],
			(*b)[8], (*b)[9], composition.shader->separate ? "10 bits" : "8 bits", TenBits(*r.stem.shader) ? "10" : "8");
	const auto value = [&](uint32_t i) { return std::bit_cast<float>(w[i]); };
	if (!TunedMap::KnownMap(w.data(), r.stem.shader->layer == Layer::Stem))
		return std::format("motion vectors of {}x{} ({}x{} projected), jitter {} {}, time {}, frames at {} {} of {}x{}", w[12], w[13], w[16], w[17],
			value(22), value(23), value(50), w[0], w[1], w[2], w[3]);
	const auto* native = NativeOf(Descriptor(r.stem, Srv, 0).ptr);
	if (!native || native->failed)
		return native ? "they failed before" : "XeFG's descriptors have no room for the dll's";
	if (port.nativeFailed & NativeNeeds(*native, r.sharp))
		return "a kernel of this kind of composition couldn't be created";
	if (r.sharp && !native->Sharpens())
		return std::format("Sharper motion can't go in the composition with HUD mode {} and debug squares {}", native->uiMode, native->debug);
	return "their kernels are still being created";
}

// A dispatch of XeFG's while these passes are on. True: another one was recorded instead of it
bool NativeSeen(Recording& r, UINT x, UINT y, UINT z)
{
	const bool warp = r.shader && (r.shader->layer == Layer::Stem || r.shader->layer == Layer::StemLow);
	const bool blend = r.shader && r.shader->layer == Layer::Blend;
	const bool splat = r.shader && r.shader->layer == Layer::Splat;
	const bool network = r.shader && (r.shader->layer >= Layer::UNet0 && r.shader->layer <= Layer::UNet10 || r.shader->layer == Layer::UNetOther);
	r.after = nullptr;
	if (network)
		return false;
	std::scoped_lock guard(lock);
	if (r.native && !blend) // what comes may read the warp's images
		LateStem(r);
	if (warp)
	{
		r.stem = { r.shader, r.rootSignature, r.pso, r.args, { x, y, z } };
		if (!RecordNativeStem(r))
		{
			UndoNativeSplat(r);
			return false;
		}
		Apply(r.list, r.rootSignature, r.pso, r.args);
		return true;
	}
	if (!blend)
	{
		UndoNativeSplat(r);
		if (splat)
			Plugin::options.columnSplatActive = false;
		if (!splat || padSplat || !RecordNativeSplat(r, { r.shader, r.rootSignature, r.pso, r.args, { x, y, z } }))
			return false;
		Apply(r.list, r.rootSignature, r.pso, r.args);
		return true;
	}

	const Capture composition{ r.shader, r.rootSignature, r.pso, r.args, { x, y, z } };
	static uint32_t without = 0; // compositions in a row
	if (r.native)
	{
		const bool done = RecordNativeBlend(r, composition);
		if (done)
		{
			without = 0;
			const auto& b = *Constants(composition);
			r.native->uiMode = b[14], r.native->debug = b[15];
			r.native->late = 0;
			if (r.ownSplat.shader)
				r.native->undone = 0;
			r.native = nullptr;
			r.ownSplat = {};
			r.blended = true;
			Apply(r.list, r.rootSignature, r.pso, r.args);
			return true;
		}
		LateStem(r);
	}
	Plugin::options.opticalActive = false;
	Plugin::options.fastWarpActive = 0;
	Plugin::CleanUiRuns(0);
	if (++without == 500) // not while the first kernels are being created
		Log::Info("Optical warp in composition and Rewritten warp: on, but XeFG's own run: {}", NativeReason(r, composition));
	// For the next evaluation
	ComPtr<ID3D12Device> device;
	if (KnownNativeBlend(r.stem, composition) && SUCCEEDED(r.list->GetDevice(IID_PPV_ARGS(&device))) && Prepare(device.Get()))
		if (auto* native = NativeOf(Descriptor(r.stem, Srv, 0).ptr))
		{
			const auto& b = *Constants(composition);
			native->matched = r.stem.pso;
			native->uiMode = b[14], native->debug = b[15];
		}
	return false;
}

// The device's CreateDescriptorHeap, hooked for good as the ones in WaveMatrix.cpp are: only the heap that XeFG creates on this thread
// inside a HeapScope is another. Another copy of the dll, or the dll that it comes from, may put a hook of its own over this one
using CreateDescriptorHeapFn = HRESULT(STDMETHODCALLTYPE*)(ID3D12Device*, const D3D12_DESCRIPTOR_HEAP_DESC*, REFIID, void**);
VtableHooks::Classes<1> deviceClasses;
thread_local bool heapScope = false, heapSeen = false;

HRESULT STDMETHODCALLTYPE HookCreateDescriptorHeap(ID3D12Device* device, const D3D12_DESCRIPTOR_HEAP_DESC* desc, REFIID riid, void** out)
{
	const auto originalCreateDescriptorHeap = reinterpret_cast<CreateDescriptorHeapFn>(deviceClasses.Original(device, 0));
	if (!heapScope || !desc || !out || desc->Type != D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV || !(desc->Flags & D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE))
		return originalCreateDescriptorHeap(device, desc, riid, out);
	heapSeen = true;
	auto more = *desc;
	more.NumDescriptors += NativeHeapDescriptors;
	// Not once more for the device that this one is in front of, if that class is hooked too
	heapScope = false;
	const HRESULT result = originalCreateDescriptorHeap(device, &more, riid, out);
	heapScope = true;
	if (FAILED(result))
		return originalCreateDescriptorHeap(device, desc, riid, out);
	auto native = std::make_unique<Native>();
	native->first = desc->NumDescriptors;
	if (SUCCEEDED(static_cast<IUnknown*>(*out)->QueryInterface(IID_PPV_ARGS(&native->heap))))
	{
		std::scoped_lock guard(lock);
		natives.push_back(std::move(native));
	}
	return result;
}
