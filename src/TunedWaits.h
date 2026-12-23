#pragma once

#include <cstdint>
#include <vector>

// Skip unneeded waits: XeFG and the network port ask for a barrier after every pass, whether or not the next one touches what it
// wrote. During XeFG's evaluation (D3D12OnVk::SkipWaits) such a barrier is only remembered, and recorded right before the first
// pass that shares memory with the ones since the last barrier, one of the two writing it. A pass that shares nothing runs
// beside them. Anything whose memory isn't known, copies, timestamps and layout changes among it, keeps its barriers as they were
struct TunedWaits
{
	struct Memory
	{
		uint64_t handle;       // VkBuffer or VkImage, whole: views of parts of one count as the same
		const void* heap;      // placed resources, null: memory of its own
		uint64_t offset, size; // in the heap
		bool write;
	};

	bool on = false;
	bool pending = false;    // a barrier was asked for since the last one recorded, and isn't recorded yet
	bool unknown = true;     // something was recorded since the last barrier whose memory isn't in used
	std::vector<Memory> used; // by what was recorded since the last barrier
	uint32_t asked = 0, skipped = 0; // since Begin: barriers remembered, and passes that ran without waiting for one

	void Begin(bool enable)
	{
		on = enable;
		asked = skipped = 0;
		// Whatever is recorded already isn't listed
		Unknown();
	}

	// A barrier was recorded, against everything before it
	void Recorded()
	{
		pending = unknown = false;
		used.clear();
	}

	void Unknown() { unknown = true; }

	// A barrier is asked for. Whether it can wait
	bool Defer()
	{
		if (!on || unknown)
			return false;
		if (!pending)
			asked++;
		return pending = true;
	}

	static bool Shares(const Memory& a, const Memory& b)
	{
		if (!a.write && !b.write)
			return false;
		return a.handle == b.handle ||
			(a.heap && a.heap == b.heap && a.offset < b.offset + b.size && b.offset < a.offset + a.size);
	}

	// Whether a pass that uses this memory has to wait for the barrier that was asked for
	bool Needed(const std::vector<Memory>& next) const
	{
		if (!pending)
			return false;
		for (const auto& a : used)
			for (const auto& b : next)
				if (Shares(a, b))
					return true;
		return false;
	}

	// A pass is recorded, after the barrier if it needed it
	void Add(const std::vector<Memory>& next)
	{
		if (!on)
			return;
		if (pending)
			skipped++;
		used.insert(used.end(), next.begin(), next.end());
	}
};
