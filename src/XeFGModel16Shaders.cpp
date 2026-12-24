#include "XeFGModel16Shaders.h"
#include "Inflate.h"
#include "Util.h"

#include <Windows.h>

#include <cstddef>
#include <cstring>
#include <format>
#include <span>
#include <stdexcept>

namespace
{
	// igxess_fg.dll 1.3.1.52 of Intel's drivers 101.8531 and 101.8626, the same but for the signature
	constexpr DWORD TimeDateStamp = 0x6924DECA;
	constexpr DWORD SizeOfImage = 0x0178A000;

	// Where a shader is: a raw deflate stream
	struct Entry
	{
		const char* name;
		uint32_t rva;
		uint32_t packedSize;
		uint32_t size;
		uint64_t hash; // FNV-1a 64 of the unpacked bytes
	};

	// The ones no libxess_fg.dll has
	constexpr Entry Entries[] = {
		{ "34510306390392534204181", 0x120E240, 4558, 6260, 0x807C06D24C61152C },
		{ "34510549607087156077416", 0x1213E40, 13992, 23908, 0x05A86009339C82A7 },
		{ "34510630495729375117249", 0x12174F0, 12733, 20828, 0x01B3225EBD5DB808 },
		{ "34511130729005347619443", 0x121A6B0, 8054, 12064, 0x4B6471B852724C77 },
		{ "34511160110267935226759", 0x121C630, 10516, 16548, 0x27BCD4FF27F2B57F },
		{ "34511460816689149022550", 0x121EF50, 9700, 14764, 0x55B985F718EF3A8A },
		{ "34511775204213202565591", 0x1221540, 8051, 12064, 0x991DE8555F493080 },
		{ "34513405466145798375150", 0x1229B90, 13992, 23908, 0x05A86009339C82A7 },
		{ "34513793361990215758205", 0x122D240, 8051, 12064, 0x991DE8555F493080 },
		{ "34515160591401652990146", 0x1239210, 8054, 12064, 0x4B6471B852724C77 },
		{ "34515410463317489640932", 0x123E350, 8700, 13700, 0xF9A8FAA60C3F2EB1 },
		{ "34515657724417237518993", 0x1240550, 8700, 13700, 0xF9A8FAA60C3F2EB1 },
		{ "34516380930220257970286", 0x1242750, 8700, 13700, 0xF9A8FAA60C3F2EB1 },
		{ "34517260297374432353812", 0x124D3C0, 8054, 12064, 0x4B6471B852724C77 },
		{ "34517625535393435596474", 0x12512C0, 12733, 20828, 0x01B3225EBD5DB808 },
		{ "34517804162798471891092", 0x1254480, 12735, 20828, 0x5F2043A83AAF4D88 },
		{ "34517926239615626135843", 0x1257640, 13992, 23908, 0x05A86009339C82A7 },
		{ "34518157918880769121294", 0x125CEF0, 8051, 12064, 0x991DE8555F493080 },
		{ "3452159554838854843181", 0x125EE70, 8701, 13700, 0xF1AED5B24E354937 },
		{ "3452703420262894380461", 0x126BA60, 13991, 23908, 0x631C66F92A3529C1 },
		{ "3452733261465573612279", 0x126F110, 8700, 13700, 0xF9A8FAA60C3F2EB1 },
		{ "3453044563380101633987", 0x1271310, 13991, 23908, 0x631C66F92A3529C1 },
		{ "345403028921287745114", 0x1278070, 12735, 20828, 0x5F2043A83AAF4D88 },
		{ "3454723847365348416138", 0x1280860, 8701, 13700, 0xF1AED5B24E354937 },
		{ "345629657834658089628", 0x12876F0, 4870, 6796, 0x5BFC1FA630A3D6B4 },
		{ "3456611144524852740280", 0x1288A00, 8051, 12064, 0x991DE8555F493080 },
		{ "345853420520350049400", 0x1299E60, 7677, 11760, 0x02E8F0F3F6F43805 },
		{ "3458799740138742970455", 0x129BC60, 12733, 20828, 0x01B3225EBD5DB808 },
		{ "3459485083775095487499", 0x12A2310, 8701, 13700, 0xF1AED5B24E354937 },
		{ "3459900000412734828113", 0x12A6710, 8541, 13588, 0x175B6600D6BF1FF3 },
		{ "3461420893142609508058", 0x12A8870, 3874, 4964, 0x46B21B6C10AACDCB },
		{ "346228873022202761969", 0x12AAC20, 3884, 4996, 0xB4282661B4089C00 },
		{ "34811228111448562003997", 0x12B1A70, 2307, 2948, 0x19AC91D25D9B1280 },
		{ "35110677435103722760616", 0x1442B40, 30341, 46472, 0xDE95CB2E04E3B720 },
		{ "35110677436203234388827", 0x144A1D0, 30339, 46288, 0xBAD698AFE01259B5 },
		{ "35111590090473372546764", 0x1460920, 30661, 47100, 0xE3B1DDC5009A6486 },
		{ "35111590091572884174975", 0x14680F0, 30527, 46912, 0x38E53880FC579389 },
		{ "35112441167526893749578", 0x148C270, 28189, 44120, 0xEC00B497FB258A4F },
		{ "35112441168626405377789", 0x1493090, 28289, 43940, 0x19CF8F49EB0B1320 },
		{ "35112790060301971959704", 0x1499F20, 30528, 46912, 0x2F217E2DA3D57164 },
		{ "35112790061401483587915", 0x14A1660, 30668, 47100, 0x82E8D19ABE2AF367 },
		{ "35115408590283900931308", 0x14C5720, 30345, 46288, 0xD9BA6EDC82E2A79D },
		{ "35115408591383412559519", 0x14CCDB0, 30349, 46472, 0xB890E2C69F3498B9 },
		{ "35115633422999433935232", 0x14D4440, 30763, 47216, 0x4B699FC20D7ECF6B },
		{ "35115633424098945563443", 0x14DBC70, 30673, 47028, 0x92F7892A14988504 },
		{ "35116352530528471137564", 0x14E3450, 28217, 43964, 0xB12D8978653E02F6 },
		{ "35116352531627982765775", 0x14EA290, 28345, 44144, 0x6FC33FBA1388BB0B },
		{ "35118300970848558985152", 0x150CCA0, 27903, 43252, 0x98E9F5B78A5A2ADB },
		{ "35118300971948070613363", 0x15139A0, 27955, 43432, 0x84B560E5361181A7 },
		{ "3515405945986881991088", 0x1544E90, 28289, 43940, 0x19CF8F49EB0B1320 },
		{ "3515405947086393619299", 0x154BD20, 28189, 44120, 0xEC00B497FB258A4F },
		{ "3515873413746975655382", 0x156E430, 27901, 43160, 0x414BCFEAF8EA706C },
		{ "3515873414846487283593", 0x1575130, 27924, 42980, 0x7AEFBE5889774319 },
		{ "3517111066626369642692", 0x1599D10, 27924, 42980, 0x7AEFBE5889774319 },
		{ "3517111067725881270903", 0x15A0A30, 27901, 43160, 0x414BCFEAF8EA706C },
		{ "351747859676298538780", 0x15A7730, 30581, 46784, 0x72178BBE483B49F6 },
		{ "351747860775810166991", 0x15AEEB0, 30472, 46596, 0x66A8282398F879E9 },
		{ "3517636129828840891412", 0x15B65C0, 30667, 47028, 0x14671331A8DE8BAF },
		{ "3517636130928352519623", 0x15BDD90, 30760, 47216, 0x2F548FA108BDD6BB },
		{ "3517979822280466713278", 0x15C55C0, 28345, 44144, 0x6FC33FBA1388BB0B },
		{ "3517979823379978341489", 0x15CC480, 28217, 43964, 0xB12D8978653E02F6 },
		{ "3518243144275597942266", 0x15D32C0, 27955, 43432, 0x84B560E5361181A7 },
		{ "3518243145375109570477", 0x15DA000, 27903, 43252, 0x98E9F5B78A5A2ADB },
		{ "3519166588561883014920", 0x15EFBE0, 30468, 46596, 0x5029C110071CC765 },
		{ "3519166589661394643131", 0x15F72F0, 30577, 46784, 0xD61BC4B2C12D5DDD },
		{ "3523094507705513878191", 0x160D950, 3169, 3880, 0x4BF074CC325B0E59 },
		{ "3524380691093124776041", 0x160E5C0, 3006, 3648, 0xA07E56E40A2BE3D4 },
		{ "3538061477285680095061", 0x1612F80, 2783, 3416, 0x9FAE9CF1A9BF9234 },
		{ "3538061481683726607905", 0x1613A60, 2781, 3416, 0x6B98D701470D08B7 },
		{ "3538061483882749864327", 0x1614540, 2781, 3416, 0xDF5A81F153EEFE96 },
	};

	uint64_t Fnv(std::span<const uint8_t> data)
	{
		uint64_t hash = 0xCBF29CE484222325;
		for (uint8_t byte : data)
			hash = (hash ^ byte) * 0x100000001B3;
		return hash;
	}

	// A file's bytes, mapped as data
	class MappedFile
	{
	public:
		explicit MappedFile(const std::filesystem::path& path)
		{
			file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
				FILE_ATTRIBUTE_NORMAL, nullptr);
			LARGE_INTEGER size{};

			if (file == INVALID_HANDLE_VALUE || !GetFileSizeEx(file, &size) || size.QuadPart <= 0)
				return;

			mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
			view = mapping ? MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0) : nullptr;

			if (view)
				bytes = { static_cast<const uint8_t*>(view), static_cast<size_t>(size.QuadPart) };
		}

		~MappedFile()
		{
			if (view)
				UnmapViewOfFile(view);
			if (mapping)
				CloseHandle(mapping);
			if (file != INVALID_HANDLE_VALUE)
				CloseHandle(file);
		}

		MappedFile(const MappedFile&) = delete;
		MappedFile& operator=(const MappedFile&) = delete;

		std::span<const uint8_t> bytes; // empty when it can't be read

	private:
		HANDLE file = INVALID_HANDLE_VALUE;
		HANDLE mapping = nullptr;
		void* view = nullptr;
	};

	std::span<const uint8_t> Part(std::span<const uint8_t> file, uint64_t offset, uint64_t size)
	{
		if (offset > file.size() || size > file.size() - offset)
			throw std::runtime_error("is cut off");

		return file.subspan(static_cast<size_t>(offset), static_cast<size_t>(size));
	}

	template <class T> T Read(std::span<const uint8_t> file, uint64_t offset)
	{
		T value;
		memcpy(&value, Part(file, offset, sizeof(T)).data(), sizeof(T));
		return value;
	}

	// The bytes at an address of the loaded image
	std::span<const uint8_t> AtRva(std::span<const uint8_t> file, uint64_t sections, uint32_t count, uint32_t rva, uint32_t size)
	{
		for (uint32_t i = 0; i < count; i++)
		{
			const auto section = Read<IMAGE_SECTION_HEADER>(file, sections + uint64_t(i) * sizeof(IMAGE_SECTION_HEADER));

			if (rva >= section.VirtualAddress && rva - section.VirtualAddress < section.SizeOfRawData &&
				size <= section.SizeOfRawData - (rva - section.VirtualAddress))
				return Part(file, uint64_t(section.PointerToRawData) + (rva - section.VirtualAddress), size);
		}

		throw std::runtime_error("has other sections than expected");
	}

	// Throws what's wrong with the file
	std::vector<XeFGModel16Shaders::Shader> Read(std::span<const uint8_t> file)
	{
		const auto dos = Read<IMAGE_DOS_HEADER>(file, 0);
		if (dos.e_magic != IMAGE_DOS_SIGNATURE || dos.e_lfanew < 0)
			throw std::runtime_error("isn't a dll");

		const auto nt = Read<IMAGE_NT_HEADERS64>(file, dos.e_lfanew);
		if (nt.Signature != IMAGE_NT_SIGNATURE || nt.OptionalHeader.Magic != IMAGE_NT_OPTIONAL_HDR64_MAGIC)
			throw std::runtime_error("isn't a 64-bit dll");

		if (nt.FileHeader.TimeDateStamp != TimeDateStamp || nt.OptionalHeader.SizeOfImage != SizeOfImage)
			throw std::runtime_error(std::format("is from another driver (build {:08X})", nt.FileHeader.TimeDateStamp));

		const uint64_t sections = uint64_t(dos.e_lfanew) + offsetof(IMAGE_NT_HEADERS64, OptionalHeader) +
			nt.FileHeader.SizeOfOptionalHeader;
		std::vector<XeFGModel16Shaders::Shader> shaders;
		shaders.reserve(std::size(Entries));

		for (const Entry& entry : Entries)
		{
			const auto packed = AtRva(file, sections, nt.FileHeader.NumberOfSections, entry.rva, entry.packedSize);
			std::vector<uint8_t> container(entry.size);

			if (!Inflate::Decoder(packed, container).Run() || Fnv(container) != entry.hash)
				throw std::runtime_error(std::format("is damaged (shader {})", entry.name));

			shaders.push_back({ entry.name, std::move(container) });
		}

		return shaders;
	}
} // namespace

XeFGModel16Shaders::Result XeFGModel16Shaders::Load()
{
	const auto path = ThisModulePath().replace_filename(FileName);
	if (GetFileAttributesW(path.c_str()) == INVALID_FILE_ATTRIBUTES)
		return {};

	// A path the code page can't show would throw
	const auto name = path.u8string();
	const std::string shown(name.begin(), name.end());

	try
	{
		const MappedFile file(path);

		if (file.bytes.empty())
			return { {}, shown + " can't be read" };

		return { Read(file.bytes), shown };
	}
	catch (const std::exception& e)
	{
		return { {}, std::format("{} {}", shown, e.what()) };
	}
}
