// RDNA 2 on native D3D12: import the ACO kernels with a direct argument table. The import is RDNA 3's and 4's too (OverclockersDirect.h)
#pragma once
#include <windows.h>
#include <dxgi1_4.h>
#include <d3d12.h>
#include <wrl/client.h>
#include <cstring>
#include <cwchar>
#include "AmdExtD3DDeviceApi.h"
#include "Flow.h"
#include "UNet.h"
#include "Matrix.h"
#ifdef __MINGW32__
__CRT_UUID_DECL(IAmdExtD3DFactory,0x014937EC,0x9288,0x446F,0xA9,0xAC,0xD7,0x5A,0x8E,0x3A,0x98,0x4F)
__CRT_UUID_DECL(IAmdExtD3DDevice5,0xBDC14598,0xB7D2,0x4A8D,0x9C,0xA5,0x67,0x84,0x8E,0x2A,0xF7,0x45)
#endif

namespace Aco22
{
    using Microsoft::WRL::ComPtr;
    static_assert(sizeof(AmdExtD3DPipelineElfInfo)==48 && upload[48]==0x37);
    inline bool Native() { return !GetProcAddress(GetModuleHandleW(L"ntdll.dll"),"wine_get_version"); }

    struct Pipeline
    {
        ComPtr<ID3D12RootSignature> root;
        ComPtr<ID3D12PipelineState> pso;
        HRESULT Create(ID3D12Device* dev,const unsigned char* object, size_t bytes, UINT threads, ID3D12RootSignature* use = nullptr)
        {
            HMODULE amd=GetModuleHandleW(L"amdxc64.dll");
            auto proc=amd ? GetProcAddress(amd,"AmdExtD3DCreateInterface") : nullptr;
            if (!proc) return E_NOINTERFACE;
            PFNAmdExtD3DCreateInterface create{};
            memcpy(&create,&proc,sizeof(proc));
            ComPtr<IAmdExtD3DFactory> factory;
            ComPtr<IAmdExtD3DDevice5> ext;
            AmdExtD3DCheckFeatureSupportFlags flags{};
            HRESULT hr=create(dev,IID_PPV_ARGS(&factory));
            if (FAILED(hr) || !factory) return E_NOINTERFACE;
            hr=factory->CreateInterface(dev,IID_PPV_ARGS(&ext));
            if (FAILED(hr) || !ext) return E_NOINTERFACE;
            hr=ext->CheckExtFeatureSupport(AmdExtD3DCheckFeatureSupportType::Flags,&flags,sizeof(flags));
            if (FAILED(hr) || !flags.pipelinePalElf) return DXGI_ERROR_UNSUPPORTED;
            root=use;
            if (!use) hr=dev->CreateRootSignature(0,rootBlob,sizeof(rootBlob),IID_PPV_ARGS(&root));
            if (FAILED(hr)) return hr;
            if (!root) return E_FAIL;
            AmdExtD3DPipelineElfInfo info{};
            info.type=AmdExtD3DStructPipelineElf;
            info.threadsPerGroup={threads,1,1};
            info.pElfBinary=object;
            info.elfSizeInBytes=bytes;
            hr=ext->CreateComputePipelineFromElf(&info,IID_PPV_ARGS(&pso));
            return SUCCEEDED(hr) && !pso ? E_FAIL : hr;
        }
    };
    struct Args : Table
    {
        // From offset to the buffer's end
        bool Add(UINT slot,ID3D12Resource* buffer,UINT64 offset=0)
        {
            const auto va=buffer->GetGPUVirtualAddress(), bytes=buffer->GetDesc().Width;
            return va && offset<bytes && Table::Add(slot,va+offset,bytes-offset);
        }
        bool Set(const UINT* k,ID3D12Resource* src,ID3D12Resource* weights,ID3D12Resource* params,ID3D12Resource* dst)
        {
            memcpy(words,k,12*sizeof(UINT));
            return Add(1,src) && Add(2,weights) && Add(3,params) && Add(4,dst);
        }
    };

    // The GPU reads this table via its embedded VA. Never overwrite a table
    // after recording, even if options change between submissions.
    using Buffers = ID3D12Resource*[5]; // the last one is the U-Net's skip tensor
    struct Direct
    {
        Grid grid;
        Args args;
        ComPtr<ID3D12Resource> table;
        Pipeline pipeline;

        // These are committed buffers. Holding them prevents pointer reuse
        // and keeps the immutable VA table valid while commands are in flight.
        ComPtr<ID3D12Resource> bound[5];
        void Retain(const Buffers& buffers)
        {
            for (UINT i = 0; i < 5; ++i)
                bound[i] = buffers[i];
        }
        bool Matches(const UINT (&words)[12], UINT groups, const Buffers& buffers) const
        {
            if (args.words[12] != groups || std::memcmp(args.words, words, sizeof(words)) != 0)
                return false;
            for (UINT i = 0; i < 5; ++i)
                if (bound[i].Get() != buffers[i])
                    return false;
            return true;
        }

        HRESULT Init(ID3D12Device* device, Target target, const Args& values, ComPtr<ID3D12Resource> buffer, Grid dispatch)
        {
            if (!target.machine) return DXGI_ERROR_UNSUPPORTED;
            if (!buffer) return E_OUTOFMEMORY;
            if (!dispatch.spatial || dispatch.spatial != values.words[12]) return E_INVALIDARG;
            grid = dispatch;
            const auto addr=buffer->GetGPUVirtualAddress();
            if (!addr || (addr>>48) || (addr&(1ull<<46)) || UINT(addr)>0xfffff000u)
                return E_INVALIDARG;
            void* mapped=nullptr;
            D3D12_RANGE none{};
            const HRESULT hr=buffer->Map(0,&none,&mapped);
            if (FAILED(hr)) return hr;
            args=values;
            memcpy(mapped,args.words,sizeof(args.words));
            D3D12_RANGE written{0,sizeof(args.words)};
            buffer->Unmap(0,&written);
            table=buffer;

            // Patch the address and distinguish pipelines bound to different immutable tables.
            Binary object;
            if (!(grid.image ? object.Load(*grid.image, target.machine) : object.Load(grid.kind, target.object)))
                return DXGI_ERROR_UNSUPPORTED;
            object.Bind(addr);
            return pipeline.Create(device, object.bytes, object.size, grid.threads);
        }
    };
}
