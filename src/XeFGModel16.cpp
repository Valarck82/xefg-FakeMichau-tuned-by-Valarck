#include "XeFGModel16.h"
#include "Log.h"
#include "XeFGModel16Shaders.h"
#include "XeFGModels.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

// XeFG's tables are std::unordered_maps, its dll and this one have the same MSVC ones (in Release), and both CRTs
// allocate from the process heap. So they can be read, copied and added to as what they are
namespace
{
	template <class T> using Table = std::unordered_map<std::string, T>;
	using Strings = std::vector<std::string>;

	struct Tensor
	{
		std::string name;
		uint32_t format; // what its texels hold, XeFG's own numbers
		uint32_t buffer; // 0: texture array, 1: buffer
		uint32_t reserved[6];
	};

	// The layers' first words: flags, the thread group's size, the pixels per thread (y, x)
	constexpr size_t ShapeBegin = 1;
	constexpr size_t ShapeEnd = 6;

	// 3x3 convolutions and heads of the flow nets
	struct FlowLayer
	{
		static constexpr size_t Channels = 6; // output channels per thread
		static constexpr size_t Stride = 15;

		std::string name;
		uint32_t words[20];
		std::vector<Tensor> outputs;
		Strings inputs;
		Strings outputNames;
		Strings reserved;
	};

	// Flow upsampling
	struct UpsampleLayer
	{
		std::string name;
		uint32_t words[12];
		std::vector<Tensor> outputs;
		Strings inputs;
		Strings outputNames;
	};

	// Warps the features with the coarse flow
	struct WarpLayer
	{
		std::string name;
		uint32_t words[10];
		std::string reserved;
		std::vector<Tensor> outputs;
		Strings inputs;
		Strings outputNames;
	};

	// The flow nets' input features
	struct FeatureLayer
	{
		std::string name;
		uint32_t words[10];
		std::vector<Tensor> outputs;
		Strings inputs;
		Strings outputNames;
	};

	// Splats of motion vectors and flows
	struct SplatLayer
	{
		std::string name;
		uint32_t words[4];
		std::vector<Tensor> outputs;
		Strings inputs;
		Strings outputNames;
		Strings reserved;
	};

	// The U-Net's first layer, which also writes the warped candidates
	struct StemLayer
	{
		std::string name;
		uint32_t words[26];
		std::string weights;
		std::vector<Tensor> outputs;
		Strings inputs;
		Strings outputNames;
		Strings reserved;
	};

	struct UNetLayer
	{
		std::string name;
		uint32_t words[22];
		std::string input;
		std::string skip;
		std::vector<Tensor> outputs;
		Strings outputNames;
		Strings reserved;
	};

	// Blends the candidates
	struct BlendLayer
	{
		std::string name;
		uint32_t words[14];
		std::string weights;
		std::string convolutionWeights; // CM's does the U-Net's last layer as well
		std::vector<Tensor> outputs;
		Strings inputs;
		Strings reserved[2];
	};

	struct Step
	{
		uint32_t block; // the class that runs it
		std::string layer;
		bool everyFrame; // false: once per pair of real frames
	};

	struct Model
	{
		std::string name;
		int32_t id;
		uint32_t parameters[3];
		std::vector<uint32_t> formats;
		const void* weights;
		const Table<UNetLayer>* unet;
		const Table<BlendLayer>* blend;
		const Table<StemLayer>* stem;
		const Table<WarpLayer>* warp;
		const Table<FeatureLayer>* features;
		const Table<FlowLayer>* flow;
		const Table<UpsampleLayer>* upsample;
		const Table<SplatLayer>* splat;
		const std::vector<Step>* steps;
	};

	// A zstd frame without its magic number, of a DXIL container without its own
	struct PackedShader
	{
		uint32_t packedSize;
		uint32_t size;
		const void* data;
		const void* dictionary; // one for all DXIL, packed too
		uint32_t dictionarySize;
		uint32_t dictionaryPackedSize;
	};

	constexpr bool SameLibrary = _ITERATOR_DEBUG_LEVEL == 0;
	static_assert(!SameLibrary || (sizeof(Table<Model>) == 0x40 && sizeof(Tensor) == 0x40 && sizeof(Step) == 0x30));
	static_assert(!SameLibrary || (sizeof(FlowLayer) == 0xD0 && sizeof(UpsampleLayer) == 0x98 && sizeof(WarpLayer) == 0xB0));
	static_assert(!SameLibrary || (sizeof(FeatureLayer) == 0x90 && sizeof(SplatLayer) == 0x90 && sizeof(StemLayer) == 0x108));
	static_assert(!SameLibrary || (sizeof(UNetLayer) == 0x100 && sizeof(BlendLayer) == 0xF8 && sizeof(Model) == 0x98));
	static_assert(sizeof(PackedShader) == 0x20);

	// The builds whose tables have been checked to be what's above. Nothing in a build says so, others aren't touched
	struct KnownBuild
	{
		DWORD timeDateStamp;
		DWORD sizeOfImage;
		const char* version;
	};

	constexpr KnownBuild KnownBuilds[] = {
		{ 0x69A70834, 0x015ED000, "1.3.1.68" },
		{ 0x69CB0F4D, 0x015ED000, "1.3.1.78" },
		{ 0x6A95ED0F, 0x015D7000, "1.3.4.95" },
	};

	std::mutex mutex;
	std::span<uint8_t> image; // the loaded library's
	Table<Model>* models = nullptr;
	Table<PackedShader>* shaders = nullptr;
	std::atomic_bool available = false;
	bool prepared = false;

	// Model 16's shaders as XeFG's table takes them, from Intel's file. Read once and kept: XeFG's table refers to them
	struct Frame
	{
		std::string name;
		std::vector<uint8_t> data;
		uint32_t size; // of the container
	};
	auto& frames = *new std::vector<Frame>;
	bool framesRead = false;

	const IMAGE_NT_HEADERS64& Header(const uint8_t* base)
	{
		return *reinterpret_cast<const IMAGE_NT_HEADERS64*>(base + reinterpret_cast<const IMAGE_DOS_HEADER*>(base)->e_lfanew);
	}

	bool InImage(const void* address, size_t size)
	{
		const auto at = static_cast<const uint8_t*>(address);
		return at >= image.data() && at < image.data() + image.size() && size <= size_t(image.data() + image.size() - at);
	}

	// Whether the 64 bytes at address can be an unordered_map of at least minimum elements: its load factor, list head
	// and size, its buckets (two pointers each) and their mask
	bool LooksLikeTable(const uint8_t* address, size_t minimum, size_t maximum)
	{
		float loadFactor;
		uint64_t words[8];
		memcpy(&loadFactor, address, sizeof(loadFactor));
		memcpy(words, address, sizeof(words));

		const uint64_t head = words[1], size = words[2], first = words[3], last = words[4], end = words[5];
		const uint64_t mask = words[6], count = words[7];

		return loadFactor == 1.0f && head && head % 16 == 0 && size >= minimum && size <= maximum && first &&
			first % 8 == 0 && last > first && end >= last && count && (count & (count - 1)) == 0 && mask == count - 1 &&
			last - first == count * 2 * sizeof(void*) && size <= count;
	}

	const Model* Find(const Table<Model>& table, int32_t id)
	{
		for (const auto& [key, model] : table)
		{
			if (model.id == id)
				return &model;
		}

		return nullptr;
	}

	// The model's own tables, one of each kind, inside the library
	bool Complete(const Model* model)
	{
		return model && InImage(model->weights, 1) && InImage(model->unet, sizeof(*model->unet)) &&
			InImage(model->blend, sizeof(*model->blend)) && InImage(model->stem, sizeof(*model->stem)) &&
			InImage(model->warp, sizeof(*model->warp)) && InImage(model->features, sizeof(*model->features)) &&
			InImage(model->flow, sizeof(*model->flow)) && InImage(model->upsample, sizeof(*model->upsample)) &&
			InImage(model->splat, sizeof(*model->splat)) && InImage(model->steps, sizeof(*model->steps)) &&
			model->stem->size() == 1 && !model->steps->empty();
	}

	bool IsShaderName(std::string_view name)
	{
		return name.size() > 3 && name[0] == '3' && name.find_first_not_of("0123456789") == name.npos;
	}

	// The layer of model 18 with the same shader as layer. The flow nets of model 15 have two more layers each
	std::string Twin(const std::string& layer)
	{
		if (layer == "i18" || layer == "i19")
			return "i17";
		if (layer == "i33" || layer == "i34")
			return "i32";
		return layer;
	}

	template <class T> void TakeOutputs(T& layer, const T& hlsl)
	{
		if (layer.outputs.size() != hlsl.outputs.size())
			throw std::runtime_error("other outputs than model 18's in " + layer.name);

		for (size_t i = 0; i < layer.outputs.size(); i++)
		{
			layer.outputs[i].format = hlsl.outputs[i].format;
			layer.outputs[i].buffer = hlsl.outputs[i].buffer;
		}
	}

	// Copies of a table's layers with the thread groups and tensors of their HLSL shaders. Never destroyed, XeFG's
	// table of models refers to them
	template <class T> Table<T>* Convert(const Table<T>& cm, const Table<T>& hlsl)
	{
		auto& table = *new Table<T>(cm);

		for (auto& [key, layer] : table)
		{
			const T& twin = hlsl.at(Twin(key));
			std::copy(twin.words + ShapeBegin, twin.words + ShapeEnd, layer.words + ShapeBegin);
			TakeOutputs(layer, twin);
		}

		return &table;
	}

	// The stem is called differently in every model
	void Rename(std::string& reference, const std::string& from, const std::string& to)
	{
		if (reference.starts_with(from + "::"))
			reference.replace(0, from.size(), to);
	}

	constexpr uint32_t HlslUNetBlock = 1;

	// The blocks model 18 has where model 17 has CM ones
	uint32_t HlslBlock(uint32_t block)
	{
		switch (block)
		{
		case 9:
			return 7; // features
		case 12:
		case 13:
			return 10; // flow convolutions
		case 23:
			return 11; // heads
		case 19:
			return 21; // upsampling
		case 20:
			return 22;
		case 14:
			return 15; // feature warp
		case 3:
			return HlslUNetBlock;
		case 4:
			return 5; // blend
		default:
			return block; // HLSL in both
		}
	}

	Model Build(const Model& cm, const Model& hlsl)
	{
		const std::string stem = cm.stem->begin()->first;
		const std::string hlslStem = hlsl.stem->begin()->first;

		Model model = cm;
		model.id = XeFGModels::HlslMultiFrame;
		model.warp = Convert(*cm.warp, *hlsl.warp);
		model.upsample = Convert(*cm.upsample, *hlsl.upsample);

		auto& flow = *Convert(*cm.flow, *hlsl.flow);
		for (auto& [key, layer] : flow)
		{
			const FlowLayer& twin = hlsl.flow->at(Twin(key));
			layer.words[FlowLayer::Channels] = twin.words[FlowLayer::Channels];
			layer.words[FlowLayer::Stride] = twin.words[FlowLayer::Stride];
		}
		model.flow = &flow;

		// i4, the second one, only exists here and is HLSL already
		auto& features = *new Table<FeatureLayer>(*cm.features);
		const FeatureLayer& hlslFeatures = hlsl.features->at("i1");
		std::copy(hlslFeatures.words, hlslFeatures.words + ShapeEnd, features.at("i1").words);
		TakeOutputs(features.at("i1"), hlslFeatures);
		model.features = &features;

		// The motion vector splat is HLSL in both, 17 and 18 have it in different thread groups
		auto& splat = *new Table<SplatLayer>(*cm.splat);
		const SplatLayer& hlslSplat = hlsl.splat->at("i38");
		std::copy(hlslSplat.words + ShapeBegin, hlslSplat.words + std::size(hlslSplat.words),
			splat.at("i38").words + ShapeBegin);
		model.splat = &splat;

		// Writes its features to a texture instead of a buffer with CM's layout
		constexpr size_t BufferLayout[] = { 8, 9, 16, 17 };
		auto& stems = *new Table<StemLayer>(*cm.stem);
		for (size_t word : BufferLayout)
			stems.at(stem).words[word] = hlsl.stem->at(hlslStem).words[word];
		TakeOutputs(stems.at(stem), hlsl.stem->at(hlslStem));
		model.stem = &stems;

		// The U-Net is the same one with other weights
		auto& unet = *new Table<UNetLayer>(*hlsl.unet);
		for (auto& [key, layer] : unet)
		{
			Rename(layer.input, hlslStem, stem);
			Rename(layer.skip, hlslStem, stem);
		}
		model.unet = &unet;

		auto& blend = *new Table<BlendLayer>(*hlsl.blend);
		for (auto& [key, layer] : blend)
		{
			for (auto& input : layer.inputs)
				Rename(input, hlslStem, stem);
		}
		model.blend = &blend;

		auto& steps = *new std::vector<Step>;
		for (const Step& step : *cm.steps)
		{
			// CM's blend does the U-Net's last layer itself
			if (auto merged = cm.blend->find(step.layer); merged != cm.blend->end())
				steps.push_back({ HlslUNetBlock, merged->second.convolutionWeights, step.everyFrame });

			steps.push_back({ HlslBlock(step.block), step.layer, step.everyFrame });
		}
		model.steps = &steps;

		return model;
	}

	// XeFG's decoder takes any zstd frame, so this is one with the container in a single uncompressed block
	Frame Pack(const XeFGModel16Shaders::Shader& shader)
	{
		constexpr uint32_t MaxBlock = 128 * 1024;
		const uint32_t size = static_cast<uint32_t>(shader.container.size());

		if (size > MaxBlock)
			throw std::runtime_error("a shader is too big for one block");

		// Single segment, content size in 4 bytes. Last block, raw
		const uint8_t descriptor = 0xA0;
		const uint32_t block = size << 3 | 1;

		Frame frame{ shader.name, {}, size };
		auto& data = frame.data;
		data.reserve(sizeof(descriptor) + 4 + 3 + size);
		data.push_back(descriptor);
		data.insert(data.end(), reinterpret_cast<const uint8_t*>(&size), reinterpret_cast<const uint8_t*>(&size) + 4);
		data.insert(data.end(), reinterpret_cast<const uint8_t*>(&block), reinterpret_cast<const uint8_t*>(&block) + 3);
		data.insert(data.end(), shader.container.begin(), shader.container.end());
		return frame;
	}

	// One of the dll's DXIL shaders, for the dictionary: block 10's, SPIR-V has another one
	PackedShader AnyDxil()
	{
		for (const auto& [name, shader] : *shaders)
		{
			if (name.starts_with("345") && InImage(shader.data, shader.packedSize) &&
				InImage(shader.dictionary, shader.dictionaryPackedSize))
				return shader;
		}

		throw std::runtime_error("no DXIL shaders");
	}

	// XeFG's tables of models and of shaders, in its writable data
	void FindTables()
	{
		models = nullptr;
		shaders = nullptr;

		auto& nt = Header(image.data());
		auto section = IMAGE_FIRST_SECTION(&nt);

		for (WORD i = 0; i < nt.FileHeader.NumberOfSections; i++, section++)
		{
			if (!(section->Characteristics & IMAGE_SCN_MEM_WRITE) || (section->Characteristics & IMAGE_SCN_MEM_EXECUTE))
				continue;

			uint8_t* begin = image.data() + section->VirtualAddress;

			for (size_t at = 0; at + sizeof(Table<Model>) <= section->Misc.VirtualSize; at += alignof(Table<Model>))
			{
				// 15, 17 and 18, and 16 where another copy of this dll added it
				constexpr size_t MinModels = 3, MaxModels = 4, MinShaders = 100, MaxShaders = 4096;

				// The models are told from the layer tables of 3 by what follows
				if (!shaders && LooksLikeTable(begin + at, MinShaders, MaxShaders))
				{
					auto table = reinterpret_cast<Table<PackedShader>*>(begin + at);
					if (IsShaderName(table->begin()->first))
						shaders = table;
				}
				else if (!models && LooksLikeTable(begin + at, MinModels, MaxModels))
				{
					auto table = reinterpret_cast<Table<Model>*>(begin + at);
					if (Find(*table, XeFGModels::CmMultiFrame) && Find(*table, XeFGModels::Cm) && Find(*table, XeFGModels::Hlsl))
						models = table;
				}
			}
		}
	}

	// Everything that can go wrong comes before the first change to XeFG's tables, but for running out of memory: then
	// what was added is taken out again. The model goes last, nothing refers to the shaders without it
	void Add()
	{
		FindTables();

		if (!models || !shaders)
			throw std::runtime_error("its tables weren't found");

		if (Find(*models, XeFGModels::HlslMultiFrame))
		{
			Log::Info("Model 16: XeFG has it already");
			return;
		}

		const Model* cm = Find(*models, XeFGModels::CmMultiFrame);
		const Model* hlsl = Find(*models, XeFGModels::Hlsl);

		if (!Complete(cm) || !Complete(hlsl))
			throw std::runtime_error("its models aren't as expected");

		// Found with this dll's hash, so XeFG finds what is added with it
		if (!shaders->contains(std::string(shaders->begin()->first)) || !models->contains(std::string(models->begin()->first)))
			throw std::runtime_error("another string hash");

		const std::pair<std::string, Model> model{ "model16", Build(*cm, *hlsl) };
		const PackedShader dxil = AnyDxil();
		std::vector<std::pair<std::string, PackedShader>> packed;

		for (const Frame& frame : frames)
		{
			PackedShader shader = dxil;
			shader.packedSize = static_cast<uint32_t>(frame.data.size());
			shader.size = frame.size;
			shader.data = frame.data.data();
			packed.push_back({ frame.name, shader });
		}

		std::vector<const std::string*> added;
		added.reserve(packed.size());
		const size_t buckets = shaders->bucket_count();

		try
		{
			for (const auto& shader : packed)
			{
				if (shaders->insert(shader).second)
					added.push_back(&shader.first);
			}

			models->insert(model);
		}
		catch (...)
		{
			for (const std::string* name : added)
				shaders->erase(*name);

			throw;
		}

		Log::Info("Model 16: added to XeFG with {} shaders, on model 15's weights ({} buckets, {} before)", added.size(),
			shaders->bucket_count(), buckets);
	}

	// What Add threw, or "" when it's done. Reading a library that isn't what its header says can fault as well: only
	// before anything was changed, Add checks the tables it changes by reading them
	std::string TryAdd()
	{
		try
		{
			Add();
			return {};
		}
		catch (const std::exception& e)
		{
			return e.what();
		}
	}

	// The first time, reads Intel's file. The mutex is held
	void ReadFrames()
	{
		std::string problem;

		try
		{
			const auto found = XeFGModel16Shaders::Load();
			std::vector<Frame> read;

			for (const auto& shader : found.shaders)
				read.push_back(Pack(shader));

			if (!read.empty())
				Log::Info("Model 16: {} shaders from {}", read.size(), found.text);
			else
				problem = found.text; // nothing without the file, most GPUs don't miss it

			frames = std::move(read);
		}
		catch (const std::exception& e)
		{
			problem = e.what();
		}

		if (!problem.empty())
			Log::Warn("Model 16: not available, {}", problem);
	}

	// Has no objects of its own to unwind
	bool Faults(void (*function)())
	{
		__try
		{
			function();
			return false;
		}
		__except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION || GetExceptionCode() == EXCEPTION_IN_PAGE_ERROR ? EXCEPTION_EXECUTE_HANDLER : EXCEPTION_CONTINUE_SEARCH)
		{
			return true;
		}
	}

	bool HaveFrames()
	{
		// A mapped file's disk can fail while it's read
		if (!std::exchange(framesRead, true) && Faults(ReadFrames))
			Log::Warn("Model 16: not available, igxess_fg.dll can't be read");

		return !frames.empty();
	}
} // namespace

bool XeFGModel16::Locate(HMODULE module)
{
	std::scoped_lock lock(mutex);
	const auto base = reinterpret_cast<uint8_t*>(module);
	const auto& nt = Header(base);
	const KnownBuild* known = nullptr;

	for (const KnownBuild& build : KnownBuilds)
	{
		if (build.timeDateStamp == nt.FileHeader.TimeDateStamp && build.sizeOfImage == nt.OptionalHeader.SizeOfImage)
			known = &build;
	}

	image = { base, nt.OptionalHeader.SizeOfImage };
	models = nullptr;
	shaders = nullptr;
	prepared = false;
	available = SameLibrary && known;
	return available;
}

bool XeFGModel16::Available() { return available; }

bool XeFGModel16::HasShaders()
{
	std::scoped_lock lock(mutex);
	return HaveFrames();
}

void XeFGModel16::Disable()
{
	Log::Error("Model 16: XeFG couldn't start with it, not used any more");
	available = false;
}

bool XeFGModel16::Prepare()
{
	std::scoped_lock lock(mutex);

	if (!available || prepared)
		return available;

	if (!HaveFrames())
		return false;

	static std::string error;
	error.clear();

	if (Faults([] { error = TryAdd(); }))
		error = "its tables can't be read";

	prepared = error.empty();
	available = prepared;

	if (!prepared)
		Log::Error("Model 16: couldn't be added to XeFG, {}. Model 18 runs instead", error);

	return prepared;
}
