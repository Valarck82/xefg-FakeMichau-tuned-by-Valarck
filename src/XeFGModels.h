// XeFG's networks and what of this dll runs with each. Everything that depends on which one runs asks this table
#pragma once

#include <cstdint>
#include <iterator>

namespace XeFGModels
{
	// XeFG's own numbers. The CM ones need Intel's D3D12 driver extension, the HLSL ones run on any GPU
	enum Id : int32_t
	{
		CmMultiFrame = 15,
		HlslMultiFrame = 16, // only the shaders, and only in two of Intel's drivers: XeFGModel16 puts it together
		Cm = 17,
		Hlsl = 18, // 17's network and weights, XeFG's default
	};

	struct Model
	{
		int32_t id;
		const char* name;      // in the tab
		const char* nameNoXmx; // the same on a GPU without XMX: Intel's Meteor Lake runs the CM kernels on dot products
		bool cm;               // CM kernels: only Intel GPUs, with the driver's D3D12 extension
		// The flow nets take no time and run once per pair of real frames. Else they run for each generated frame
		bool multiFrame;
		// The dll's kernels for its layers: wave matrices (WaveMatrix) and the network port (NetworkPort)
		bool ownKernels;
		// Flow nets that run at 0.5, their flows scaled to the frame's time and shared by a pair's frames
		bool scaledFlows;
		bool sharpBlend;
		// Halved depth and motion vectors, and the padded splat for ones smaller than the output
		bool smallInputs;
	};

	// Model 16's passes aren't known to the dll. Of the CM ones only the splats and 17's stem are HLSL and are
	inline constexpr Model All[] = {
		{ CmMultiFrame, "XMX multi frame", "Intel multi frame", true, true, false, false, false, true },
		{ HlslMultiFrame, "multi frame", "multi frame", false, true, false, false, false, false },
		{ Cm, "XMX", "Intel", true, false, false, true, false, true },
		{ Hlsl, "default", "default", false, false, true, true, true, true },
	};

	// The default one for a number that isn't in the table
	constexpr const Model& Get(int32_t id)
	{
		for (const Model& model : All)
		{
			if (model.id == id)
				return model;
		}

		return All[std::size(All) - 1];
	}

	static_assert(Get(0).id == Hlsl);
} // namespace XeFGModels
