// Runs the dll's padded motion vector splats (FakeMichau's, shaders/XeFGSplatPadded*.h) on Windows' D3D12, on WARP: the ones of models 18, 17 and
// 15, for normal and inverted depth, each with a pipeline and a list of one root signature like XeFG's, and of one with constants added at its
// end, as ReShade add-ons like RenoDX do. Every one has to leave the same vectors, and a surface that grows no holes. In the workflow:
// cl /std:c++20 /EHsc /I src\shaders src\shaders\tuned\check_splat.cpp d3d12.lib dxgi.lib
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <vector>

#include "XeFGSplatPadded.h"
#include "XeFGSplatPaddedCm.h"
#include "XeFGSplatPaddedInverted.h"

using Microsoft::WRL::ComPtr;
#define CHECK(x) do { if (const HRESULT hr = (x); FAILED(hr)) { printf("%s: %08X\n", #x, unsigned(hr)); return false; } } while (0)

constexpr UINT W = 128, H = 128; // cells, and as many motion vectors
constexpr UINT64 Size = W * H * 8;

struct Kernel
{
	const char* name;
	const void* data;
	size_t size;
	UINT constants, uav, rows;
	bool inverted;
};
const Kernel Kernels[] = {
	{ "model 18", XeFGSplatPadded, sizeof(XeFGSplatPadded), 0, 0, 8, false },
	{ "model 18, inverted", XeFGSplatPaddedInverted, sizeof(XeFGSplatPaddedInverted), 0, 0, 8, true },
	{ "model 17", XeFGSplatPadded17, sizeof(XeFGSplatPadded17), 5, 8, 16, false },
	{ "model 17, inverted", XeFGSplatPadded17Inverted, sizeof(XeFGSplatPadded17Inverted), 5, 8, 16, true },
	{ "model 15", XeFGSplatPadded15, sizeof(XeFGSplatPadded15), 0, 0, 16, false },
	{ "model 15, inverted", XeFGSplatPadded15Inverted, sizeof(XeFGSplatPadded15Inverted), 0, 0, 16, true },
};

// A square that grows by a quarter around its middle, in front of a background that moves to the right
bool Front(UINT x, UINT y) { return x >= 40 && x < 88 && y >= 40 && y < 88; }

bool Run(ID3D12Device* device, const Kernel& kernel, bool added, std::vector<uint32_t>& cells)
{
	const D3D12_DESCRIPTOR_RANGE srv{ D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 0, 0, 0 }, uav{ D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, kernel.uav, 0, 0 };
	D3D12_ROOT_PARAMETER p[4]{};
	p[0].ParameterType = p[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
	p[0].Constants = { kernel.constants, 0, 10 };
	p[3].Constants = { 13, 50, 13 };
	p[1].ParameterType = p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
	p[1].DescriptorTable = { 1, &srv };
	p[2].DescriptorTable = { 1, &uav };
	const D3D12_ROOT_SIGNATURE_DESC rootDesc{ added ? 4u : 3u, p };
	ComPtr<ID3DBlob> blob;
	ComPtr<ID3D12RootSignature> root;
	ComPtr<ID3D12PipelineState> pso;
	CHECK(D3D12SerializeRootSignature(&rootDesc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, nullptr));
	CHECK(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root)));
	const D3D12_COMPUTE_PIPELINE_STATE_DESC psoDesc{ root.Get(), { kernel.data, kernel.size } };
	CHECK(device->CreateComputePipelineState(&psoDesc, IID_PPV_ARGS(&pso)));

	const auto resource = [&](D3D12_HEAP_TYPE type, const D3D12_RESOURCE_DESC& desc, D3D12_RESOURCE_STATES state, ComPtr<ID3D12Resource>& out)
	{
		const D3D12_HEAP_PROPERTIES heap{ type };
		return device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr, IID_PPV_ARGS(&out));
	};
	const auto buffer = [](UINT64 size, D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE)
	{
		return D3D12_RESOURCE_DESC{ D3D12_RESOURCE_DIMENSION_BUFFER, 0, size, 1, 1, 1, DXGI_FORMAT_UNKNOWN, { 1, 0 }, D3D12_TEXTURE_LAYOUT_ROW_MAJOR, flags };
	};
	const auto texture = [](DXGI_FORMAT format)
	{
		return D3D12_RESOURCE_DESC{ D3D12_RESOURCE_DIMENSION_TEXTURE2D, 0, W, H, 1, 1, format, { 1, 0 } };
	};
	constexpr UINT VectorPitch = W * 8, DepthPitch = W * 4; // both multiples of 256
	constexpr UINT64 DepthAt = VectorPitch * H;
	ComPtr<ID3D12Resource> vectors, depths, splat, readback, upload;
	CHECK(resource(D3D12_HEAP_TYPE_DEFAULT, texture(DXGI_FORMAT_R32G32_FLOAT), D3D12_RESOURCE_STATE_COPY_DEST, vectors));
	CHECK(resource(D3D12_HEAP_TYPE_DEFAULT, texture(DXGI_FORMAT_R32_FLOAT), D3D12_RESOURCE_STATE_COPY_DEST, depths));
	CHECK(resource(D3D12_HEAP_TYPE_DEFAULT, buffer(Size, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, splat));
	CHECK(resource(D3D12_HEAP_TYPE_READBACK, buffer(Size), D3D12_RESOURCE_STATE_COPY_DEST, readback));
	CHECK(resource(D3D12_HEAP_TYPE_UPLOAD, buffer(DepthAt + DepthPitch * H), D3D12_RESOURCE_STATE_GENERIC_READ, upload));
	uint8_t* bytes = nullptr;
	CHECK(upload->Map(0, nullptr, reinterpret_cast<void**>(&bytes)));
	for (UINT y = 0; y < H; y++)
	{
		for (UINT x = 0; x < W; x++)
		{
			const bool front = Front(x, y);
			const float vector[2] = { front ? (float(x) - 63.5f) * 0.25f : 6.0f, front ? (float(y) - 63.5f) * 0.25f : 0.0f };
			const float nearness = front ? 0.5f : 0.1f, depth = kernel.inverted ? nearness : 1.0f - nearness;
			memcpy(bytes + y * VectorPitch + x * 8, vector, sizeof(vector));
			memcpy(bytes + DepthAt + y * DepthPitch + x * 4, &depth, sizeof(depth));
		}
	}
	upload->Unmap(0, nullptr);

	ComPtr<ID3D12DescriptorHeap> heap;
	const D3D12_DESCRIPTOR_HEAP_DESC heapDesc{ D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 3, D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE };
	CHECK(device->CreateDescriptorHeap(&heapDesc, IID_PPV_ARGS(&heap)));
	const UINT step = device->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
	auto cpu = heap->GetCPUDescriptorHandleForHeapStart();
	auto gpu = heap->GetGPUDescriptorHandleForHeapStart();
	device->CreateShaderResourceView(vectors.Get(), nullptr, cpu);
	cpu.ptr += step;
	device->CreateShaderResourceView(depths.Get(), nullptr, cpu);
	cpu.ptr += step;
	D3D12_UNORDERED_ACCESS_VIEW_DESC view{ DXGI_FORMAT_R32_TYPELESS, D3D12_UAV_DIMENSION_BUFFER };
	view.Buffer = { 0, UINT(Size / 4), 0, 0, D3D12_BUFFER_UAV_FLAG_RAW };
	device->CreateUnorderedAccessView(splat.Get(), nullptr, &view, cpu);

	ComPtr<ID3D12CommandQueue> queue;
	ComPtr<ID3D12CommandAllocator> allocator;
	ComPtr<ID3D12GraphicsCommandList> cmd;
	ComPtr<ID3D12Fence> fence;
	const D3D12_COMMAND_QUEUE_DESC queueDesc{ D3D12_COMMAND_LIST_TYPE_DIRECT };
	CHECK(device->CreateCommandQueue(&queueDesc, IID_PPV_ARGS(&queue)));
	CHECK(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator)));
	CHECK(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr, IID_PPV_ARGS(&cmd)));
	const auto copy = [&](ID3D12Resource* to, UINT64 at, DXGI_FORMAT format, UINT pitch)
	{
		D3D12_TEXTURE_COPY_LOCATION source{ upload.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT }, target{ to, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX };
		source.PlacedFootprint = { at, { format, W, H, 1, pitch } };
		target.SubresourceIndex = 0;
		cmd->CopyTextureRegion(&target, 0, 0, 0, &source, nullptr);
	};
	const auto transition = [&](ID3D12Resource* of, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after)
	{
		D3D12_RESOURCE_BARRIER barrier{ D3D12_RESOURCE_BARRIER_TYPE_TRANSITION };
		barrier.Transition = { of, 0, before, after };
		cmd->ResourceBarrier(1, &barrier);
	};
	copy(vectors.Get(), 0, DXGI_FORMAT_R32G32_FLOAT, VectorPitch);
	copy(depths.Get(), DepthAt, DXGI_FORMAT_R32_FLOAT, DepthPitch);
	transition(vectors.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
	transition(depths.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

	ID3D12DescriptorHeap* heaps[] = { heap.Get() };
	cmd->SetDescriptorHeaps(1, heaps);
	cmd->SetComputeRootSignature(root.Get());
	cmd->SetPipelineState(pso.Get());
	const struct { uint32_t in[2], out[2]; float scale[2]; int32_t vectorBase[2], depthBase[2]; } constants{ { W, H }, { W, H }, { 1, 1 } };
	cmd->SetComputeRoot32BitConstants(0, 10, &constants, 0);
	cmd->SetComputeRootDescriptorTable(1, gpu);
	gpu.ptr += 2 * step;
	cmd->SetComputeRootDescriptorTable(2, gpu);
	cmd->Dispatch(W / 8, H / kernel.rows, 1);
	transition(splat.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
	cmd->CopyBufferRegion(readback.Get(), 0, splat.Get(), 0, Size);
	CHECK(cmd->Close());
	ID3D12CommandList* lists[] = { cmd.Get() };
	queue->ExecuteCommandLists(1, lists);
	CHECK(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
	CHECK(queue->Signal(fence.Get(), 1));
	CHECK(fence->SetEventOnCompletion(1, nullptr));
	CHECK(device->GetDeviceRemovedReason());
	uint32_t* data = nullptr;
	CHECK(readback->Map(0, nullptr, reinterpret_cast<void**>(&data)));
	cells.assign(data, data + Size / 4);
	readback->Unmap(0, nullptr);
	return true;
}

int main()
{
	ComPtr<IDXGIFactory4> factory;
	ComPtr<IDXGIAdapter> warp;
	ComPtr<ID3D12Device> device;
	if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))) || FAILED(factory->EnumWarpAdapter(IID_PPV_ARGS(&warp))) ||
		FAILED(D3D12CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device))))
	{
		printf("no WARP device\n");
		return 1;
	}

	int failed = 0;
	std::vector<uint32_t> first;
	for (const auto& kernel : Kernels)
	{
		for (const bool added : { false, true })
		{
			std::vector<uint32_t> cells;
			if (!Run(device.Get(), kernel, added, cells))
			{
				failed++;
				printf("%s%s: FAILED\n", kernel.name, added ? ", longer root signature" : "");
				continue;
			}
			// Which of two pixels pads a cell depends on who comes first, so those (priority 0) only count as such
			size_t landed = 0, padded = 0, holes = 0, different = 0;
			for (auto& cell : cells)
			{
				const bool pad = cell >> 31 && !(cell >> 16 & 0x7FFF);
				landed += cell >> 31 && !pad;
				padded += pad;
				if (pad)
					cell = 0x80000000u;
			}
			// Well inside of where the square lands, all cells are the square's
			for (UINT y = 40; y < 88; y++)
				for (UINT x = 40; x < 88; x++)
					holes += (cells[y * W + x] >> 16 & 0x7FFF) < 0x3000;
			if (first.empty())
				first = cells;
			for (size_t i = 0; i < cells.size(); i++)
				different += cells[i] != first[i];
			const bool good = landed && !holes && !different;
			failed += !good;
			printf("%s%s: %zu cells landed on, %zu padded, %zu holes in the square, %zu other than the first's%s\n", kernel.name,
				added ? ", longer root signature" : "", landed, padded, holes, different, good ? "" : " FAILED");
		}
	}
	printf("%d failed\n", failed);
	return failed;
}
