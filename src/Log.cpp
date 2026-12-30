#include "Log.h"
#include "Util.h"

#include <Windows.h>

#include <fstream>
#include <mutex>

// The log of the session before is kept beside it: after a freeze the game is often started again before anyone asks for the log.
// Not one of a start that never got to a generated frame, as a launcher's, over one that did: those are about 1 KB
static std::ofstream Open()
{
	constexpr uintmax_t Short = 2048;
	const auto path = ThisModulePath().replace_extension(L".log");
	std::error_code error;
	if (const auto size = std::filesystem::file_size(path, error); !error && size >= Short)
		std::filesystem::rename(path, ThisModulePath().replace_extension(L".previous.log"), error); // over the one there. Fails: it's lost
	return std::ofstream(path, std::ios::trunc);
}

void Log::Write(std::string_view level, std::string_view message)
{
	static std::mutex mutex;
	static std::ofstream file = Open();

	SYSTEMTIME now;
	GetLocalTime(&now);
	auto line = std::format("[{:02}:{:02}:{:02}.{:03}] [{}] {}\n", now.wHour, now.wMinute, now.wSecond,
		now.wMilliseconds, level, message);

	std::scoped_lock lock(mutex);
	OutputDebugStringA(line.c_str());
	file << line << std::flush;
}
