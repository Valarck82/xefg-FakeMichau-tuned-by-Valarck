// Overclockers.h's kernels on native D3D12: one root signature and one pipeline for each, whatever the buffers, the sizes and the
// constants. The way a kernel gets its arguments is from Overclockers' XeFG-Native-ACO (https://github.com/Overclockers/XeFG-Native-ACO,
// GPLv3): all of them in root constants, and the descriptors of XeFG's own textures in tables
#pragma once
#include "Direct22.h"
#include "Overclockers.h"
#include <span>
#include <vector>

namespace Overclockers
{
    using Microsoft::WRL::ComPtr;

    // The tables of a pass: 1 to 3 are SRVs, 4 is a UAV. Null: the kernel doesn't read it
    struct Tables { D3D12_GPU_DESCRIPTOR_HANDLE at[4]{}; };

    // And the ones of the last layer and the composition in one, by the kernel's sets from 1 on: the flow, the image to write, the U-Net's
    // input, the network's weights of the blends, their scales with their biases next to them, the older frame, the newer one, the motion
    // vectors, the threshold texture, and the motion map's two images next to each other
    constexpr UINT ComposeTables = 10, ComposeCounts[ComposeTables] = { 1, 1, 1, 1, 2, 1, 1, 1, 1, 2 }, ComposeTarget = 1;
    using ComposeHandles = D3D12_GPU_DESCRIPTOR_HANDLE[ComposeTables];

    struct Pipelines
    {
        ComPtr<ID3D12RootSignature> root, compose; // the second is TailCompose's
        ComPtr<ID3D12PipelineState> pso[size_t(Kernel::Count)];

        ID3D12RootSignature* RootOf(Kernel kernel) const { return (kernel == Kernel::TailCompose ? compose : root).Get(); }

        // 48 constants and a table for each of counts, whose descriptors are SRVs but for the one that is written
        static HRESULT CreateRoot(ID3D12Device* device, std::span<const UINT> counts, UINT written, ComPtr<ID3D12RootSignature>& made)
        {
            if (made)
                return S_OK;
            const auto proc = GetProcAddress(GetModuleHandleW(L"d3d12.dll"), "D3D12SerializeVersionedRootSignature");
            if (!proc)
                return E_NOINTERFACE;
            PFN_D3D12_SERIALIZE_VERSIONED_ROOT_SIGNATURE serialize{};
            std::memcpy(&serialize, &proc, sizeof(proc));

            D3D12_DESCRIPTOR_RANGE1 ranges[ComposeTables]{};
            D3D12_ROOT_PARAMETER1 parameters[ComposeTables + 1]{};
            UINT srv = 0;
            parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
            parameters[0].Constants = { 0, 0, 48 };
            parameters[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            for (UINT i = 0; i < counts.size(); i++)
            {
                const bool write = i == written;
                ranges[i] = { write ? D3D12_DESCRIPTOR_RANGE_TYPE_UAV : D3D12_DESCRIPTOR_RANGE_TYPE_SRV, counts[i], write ? 0 : srv, 0,
                    D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
                if (!write)
                    srv += counts[i];
                parameters[i + 1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
                parameters[i + 1].DescriptorTable = { 1, &ranges[i] };
                parameters[i + 1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            }
            D3D12_VERSIONED_ROOT_SIGNATURE_DESC desc{};
            desc.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
            desc.Desc_1_1 = { UINT(counts.size()) + 1, parameters, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
            ComPtr<ID3DBlob> blob;
            if (const HRESULT hr = serialize(&desc, &blob, nullptr); FAILED(hr))
                return hr;
            return device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&made));
        }

        HRESULT Create(ID3D12Device* device, const Target& target, Kernel kernel)
        {
            const auto* object = Find(target, kernel);
            if (!object)
                return DXGI_ERROR_UNSUPPORTED;
            constexpr UINT NetworkCounts[4] = { 1, 1, 1, 1 };
            if (const HRESULT hr = kernel == Kernel::TailCompose ? CreateRoot(device, ComposeCounts, ComposeTarget, compose) :
                CreateRoot(device, NetworkCounts, 3, root); FAILED(hr))
                return hr;
            std::vector<unsigned char> bytes(object->bytes);
            if (!Load(*object, bytes.data(), bytes.size()))
                return E_FAIL;
            Aco22::Pipeline made;
            HRESULT hr = made.Create(device, bytes.data(), bytes.size(), Threads, RootOf(kernel));
            // As theirs: a driver may take Navi 44's only as Navi 48's, whose instructions are the same
            if (FAILED(hr) && target.machine == 0x48)
            {
                bytes[48] = 0x4e;
                hr = made.Create(device, bytes.data(), bytes.size(), Threads, RootOf(kernel));
            }
            if (SUCCEEDED(hr))
                pso[size_t(kernel)] = made.pso;
            return hr;
        }
    };
}
