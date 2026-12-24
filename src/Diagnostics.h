#pragma once

#include "XmxUploads.h"

#include <d3d12.h>

#include <cstdint>

// What a report from an Intel GPU has to say, in the log
namespace Diagnostics
{
	// An XeFG context is being created: XeFG, Intel's driver and its extension by version and path, and how the XMX
	// networks' constants get to the GPU. Only where Intel's extension is loaded or for an XMX network (xmxNetwork)
	void ContextCreated(int32_t model, bool xmxNetwork, XmxUploads::Mode uploads);

	// Logs why device was removed, once, when it is, with what DRED recorded where that is on (OptiScaler's D3D12DRED or
	// the game's own switch for it). Not on vkd3d-proton and D3D12OnVk, neither has it
	void DeviceRemoved(ID3D12Device* device);
} // namespace Diagnostics
