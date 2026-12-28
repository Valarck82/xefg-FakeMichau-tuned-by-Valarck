// Creates every one of this fork's native D3D12 kernels (TunedOpticalDxil.h, TunedUNetStock.hlsl) on Windows' own D3D12, on WARP: whether its runtime takes them,
// with their root signatures. A GPU's driver may still not: NetworkPort.cpp then says which and why in the dll's log. In the workflow:
// cl /std:c++20 /EHsc src\shaders\tuned\check_native.cpp d3d12.lib dxgi.lib
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <cstdint>
#include <cstdio>
#include <iterator>

using Microsoft::WRL::ComPtr;

// As in NetworkPort.cpp and TunedNative.inl
struct Blob
{
	const uint8_t* data;
	size_t size;
};
struct NativeKernel
{
	Blob blob;
	const uint8_t* xefg;
	uint32_t xefgCount;
	const uint8_t* own;
	uint32_t ownCount, words;
	Blob wave32{};
	const uint8_t* from{};
};
constexpr uint8_t NativeWrite = 128;
#include "TunedOpticalDxil.h"
#include "TunedSharpBlend.h"
#include "TunedCopyReal.h"
#include "TunedMatchHudless.h"
#include "TunedScaledInputs.h"
#include "TunedTakeHudless.h"
#include "TunedUNetScaleDxil.h"
#include "../PortCudaHalf.h"

int main()
{
	ComPtr<IDXGIFactory4> factory;
	ComPtr<IDXGIAdapter> warp;
	ComPtr<ID3D12Device> device;
	if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) || FAILED(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp))) ||
		FAILED(D3D12CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device))))
	{
		printf("no WARP device, nothing checked\n");
		return 0;
	}

	uint32_t highest = 0;
	for (uint32_t model = 0x68; model >= 0x60 && !highest; model--)
		if (D3D12_FEATURE_DATA_SHADER_MODEL data{ D3D_SHADER_MODEL(model) };
			SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &data, sizeof(data))))
			highest = data.HighestShaderModel;
	D3D12_FEATURE_DATA_D3D12_OPTIONS1 waves{};
	device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &waves, sizeof(waves));
	printf("WARP: Shader Model %x, waves of %u to %u\n", highest, waves.WaveLaneCountMin, waves.WaveLaneCountMax);

	int checked = 0, failed = 0;
	const auto check = [&](const char* name, const char* version, const Blob& blob)
	{
		ComPtr<ID3D12RootSignature> root;
		ComPtr<ID3D12PipelineState> pso;
		HRESULT result = device->CreateRootSignature(0, blob.data, blob.size, IID_PPV_ARGS(&root));
		const bool rooted = SUCCEEDED(result);
		if (rooted)
		{
			const D3D12_COMPUTE_PIPELINE_STATE_DESC desc{ root.Get(), { blob.data, blob.size } };
			result = device->CreateComputePipelineState(&desc, IID_PPV_ARGS(&pso));
		}
		checked++;
		failed += FAILED(result);
		printf("%-24s%s %6zu bytes: %08X%s\n", name, version, blob.size, unsigned(result), SUCCEEDED(result) ? "" : rooted ? " FAILED" :
			" FAILED (root signature)");
	};
	for (size_t i = 0; i < std::size(NativeKernels); i++)
	{
		check(NativeNames[i], "", NativeKernels[i]->blob);
		if (NativeKernels[i]->wave32.data && highest >= 0x66 && waves.WaveLaneCountMin <= 32 && waves.WaveLaneCountMax >= 32)
			check(NativeNames[i], " (waves of 32)", NativeKernels[i]->wave32);
	}
	check("CopyReal", "", { TunedCopyReal, sizeof(TunedCopyReal) });
	check("MatchHudless", "", { TunedMatchHudless, sizeof(TunedMatchHudless) });
	check("ScaledInputs", "", { TunedScaledInputs, sizeof(TunedScaledInputs) });
	check("TakeHudless", "", { TunedTakeHudless, sizeof(TunedTakeHudless) });
	check("UNetStockDown", "", { TunedUNetStockDownDxil, sizeof(TunedUNetStockDownDxil) });
	check("UNetStockEdge", "", { TunedUNetStockEdgeDxil, sizeof(TunedUNetStockEdgeDxil) });
	check("UNetStockUpscale", "", { TunedUNetStockUpscaleDxil, sizeof(TunedUNetStockUpscaleDxil) });
	check("PortCudaHalfIn", "", { PortCudaHalfIn, sizeof(PortCudaHalfIn) });
	check("PortCudaHalfOut", "", { PortCudaHalfOut, sizeof(PortCudaHalfOut) });
	check("SharpBlend", "", { SharpBlend, sizeof(SharpBlend) });
	if (D3D12_FEATURE_DATA_D3D12_OPTIONS4 types{}; SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS4, &types, sizeof(types))) &&
		types.Native16BitShaderOpsSupported)
		check("SharpBlendHalf", "", { SharpBlendHalf, sizeof(SharpBlendHalf) });
	printf("%d created, %d failed\n", checked - failed, failed);
	return failed;
}
