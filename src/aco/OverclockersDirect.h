// Overclockers.h's kernels on native D3D12: one root signature and one pipeline for each, whatever the buffers, the sizes and the
// constants. The way a kernel gets its arguments is from Overclockers' XeFG-Native-ACO (https://github.com/Overclockers/XeFG-Native-ACO,
// GPLv3): all of them in root constants, and the descriptors of XeFG's own textures in tables
#pragma once
#include "Direct22.h"
#include "Overclockers.h"
#include <vector>

namespace Overclockers
{
    using Microsoft::WRL::ComPtr;

    // The tables of a pass: 1 to 3 are SRVs, 4 is a UAV. Null: the kernel doesn't read it
    struct Tables { D3D12_GPU_DESCRIPTOR_HANDLE at[4]{}; };

    struct Pipelines
    {
        ComPtr<ID3D12RootSignature> root;
        ComPtr<ID3D12PipelineState> pso[size_t(Kernel::Count)];

        HRESULT CreateRoot(ID3D12Device* device)
        {
            if (root)
                return S_OK;
            const auto proc = GetProcAddress(GetModuleHandleW(L"d3d12.dll"), "D3D12SerializeVersionedRootSignature");
            if (!proc)
                return E_NOINTERFACE;
            PFN_D3D12_SERIALIZE_VERSIONED_ROOT_SIGNATURE serialize{};
            std::memcpy(&serialize, &proc, sizeof(proc));

            D3D12_DESCRIPTOR_RANGE1 ranges[4]{};
            D3D12_ROOT_PARAMETER1 parameters[5]{};
            parameters[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
            parameters[0].Constants = { 0, 0, 48 };
            parameters[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            for (UINT i = 0; i < 4; i++)
            {
                ranges[i] = { i < 3 ? D3D12_DESCRIPTOR_RANGE_TYPE_SRV : D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, i < 3 ? i : 0, 0,
                    D3D12_DESCRIPTOR_RANGE_FLAG_NONE, D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND };
                parameters[i + 1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
                parameters[i + 1].DescriptorTable = { 1, &ranges[i] };
                parameters[i + 1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
            }
            D3D12_VERSIONED_ROOT_SIGNATURE_DESC desc{};
            desc.Version = D3D_ROOT_SIGNATURE_VERSION_1_1;
            desc.Desc_1_1 = { 5, parameters, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE };
            ComPtr<ID3DBlob> blob;
            if (const HRESULT hr = serialize(&desc, &blob, nullptr); FAILED(hr))
                return hr;
            return device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root));
        }

        HRESULT Create(ID3D12Device* device, const Target& target, Kernel kernel)
        {
            const auto* object = Find(target, kernel);
            if (!object)
                return DXGI_ERROR_UNSUPPORTED;
            if (const HRESULT hr = CreateRoot(device); FAILED(hr))
                return hr;
            std::vector<unsigned char> bytes(object->bytes);
            if (!Load(*object, bytes.data(), bytes.size()))
                return E_FAIL;
            Aco22::Pipeline made;
            HRESULT hr = made.Create(device, bytes.data(), bytes.size(), Threads, root.Get());
            // As theirs: a driver may take Navi 44's only as Navi 48's, whose instructions are the same
            if (FAILED(hr) && target.machine == 0x48)
            {
                bytes[48] = 0x4e;
                hr = made.Create(device, bytes.data(), bytes.size(), Threads, root.Get());
            }
            if (SUCCEEDED(hr))
                pso[size_t(kernel)] = made.pso;
            return hr;
        }
    };
}
