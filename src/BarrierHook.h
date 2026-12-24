// The one hook on the command lists' ResourceBarrier, for the two parts of the dll that look at XeFG's barriers: the flow
// scaling of model 17 (NetworkPort::TakeBarriers) and its constants' uploads (XmxUploads::TakeBarriers)
#pragma once

#include <d3d12.h>

namespace BarrierHook
{
	// Hooks list's class, false: too many classes
	bool Install(ID3D12GraphicsCommandList* list);

	// Records barriers past the hook
	void Record(ID3D12GraphicsCommandList* list, UINT count, const D3D12_RESOURCE_BARRIER* barriers);
} // namespace BarrierHook
