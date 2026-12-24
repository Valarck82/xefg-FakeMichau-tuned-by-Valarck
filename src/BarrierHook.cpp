#include "BarrierHook.h"
#include "D3D12Vtables.h"
#include "NetworkPort.h"
#include "VtableHooks.h"
#include "XmxUploads.h"

namespace
{
	using BarrierFn = void(STDMETHODCALLTYPE*)(ID3D12GraphicsCommandList*, UINT, const D3D12_RESOURCE_BARRIER*);

	VtableHooks::Classes<1> classes;

	BarrierFn Original(ID3D12GraphicsCommandList* list) { return reinterpret_cast<BarrierFn>(classes.Original(list, 0)); }

	// Runs for every list of the class. Unless one of the two takes the call it only tail calls the original, so hooks
	// behind it see their caller's return address and no frame of the dll's
	void STDMETHODCALLTYPE Hook(ID3D12GraphicsCommandList* list, UINT count, const D3D12_RESOURCE_BARRIER* barriers)
	{
		if (NetworkPort::TakeBarriers(list, count, barriers) || XmxUploads::TakeBarriers(list, count, barriers))
			return;
		return Original(list)(list, count, barriers);
	}
} // namespace

bool BarrierHook::Install(ID3D12GraphicsCommandList* list)
{
	static constexpr VtableHooks::Classes<1>::Hooks hooks{ { "ResourceBarrier", &Hook } };
	return classes.Hook(list, D3D12Vtables::GraphicsCommandListMethods, hooks);
}

void BarrierHook::Record(ID3D12GraphicsCommandList* list, UINT count, const D3D12_RESOURCE_BARRIER* barriers)
{
	// A list whose class was never hooked: where there is no flow scaling and no upload to look at
	if (!classes.Knows(list))
		return list->ResourceBarrier(count, barriers);
	Original(list)(list, count, barriers);
}
