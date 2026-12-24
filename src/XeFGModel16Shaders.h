// The HLSL shaders of XeFG's model 16, read at runtime from the user's own copy of Intel's igxess_fg.dll 1.3.1.52. The dll
// carries none of them, only where they are in that file and their hashes
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace XeFGModel16Shaders
{
	constexpr wchar_t FileName[] = L"igxess_fg.dll";

	struct Shader
	{
		const char* name;              // XeFG's: the block's number and a hash of its specialization
		std::vector<uint8_t> container; // DXIL, without the 4 bytes of "DXBC"
	};

	struct Result
	{
		std::vector<Shader> shaders; // all of them or none
		std::string text;            // the file they are from, or what's wrong with it, empty when there is none
	};

	// From the file next to this dll. It's only read, never loaded as a dll
	Result Load();
} // namespace XeFGModel16Shaders
