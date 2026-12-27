// RDNA 2 on native D3D12. Import the ACO refinement kernel with a direct argument table.
#pragma once
#include <windows.h>
#include <dxgi1_4.h>
#include <d3d12.h>
#include <wrl/client.h>
#include <cstring>
#include <cwchar>
#include "AmdExtD3DDeviceApi.h"
#include "DirectTargets.h"
#ifdef __MINGW32__
__CRT_UUID_DECL(IAmdExtD3DFactory,0x014937EC,0x9288,0x446F,0xA9,0xAC,0xD7,0x5A,0x8E,0x3A,0x98,0x4F)
__CRT_UUID_DECL(IAmdExtD3DDevice5,0xBDC14598,0xB7D2,0x4A8D,0x9C,0xA5,0x67,0x84,0x8E,0x2A,0xF7,0x45)
#endif

namespace Aco22
{
    using Microsoft::WRL::ComPtr;
    static_assert(sizeof(AmdExtD3DPipelineElfInfo)==48 && upload[48]==0x37);
    // Only the real kernel PCI IDs are eligible, never an adapter name or an override.
    struct Target { const unsigned char* object = nullptr; const char* name = nullptr; };
    constexpr Target Select(UINT ids)
    {
        if ((ids >> 16) != 0x1002) return {};
        switch (ids & 0xffff)
        {
        case 0x73a1: case 0x73a2: case 0x73a3: case 0x73a5:
        case 0x73ab: case 0x73ae: case 0x73af: case 0x73bf: return {gfx1030,"gfx1030"};
        case 0x73c3: case 0x73ce: case 0x73df: return {upload,"gfx1031"};
        case 0x73e0: case 0x73e1: case 0x73e3: case 0x73ef: case 0x73ff: return {gfx1032,"gfx1032"};
        case 0x163f: case 0x1435: return {gfx1033,"gfx1033"};
        case 0x7421: case 0x7422: case 0x7423: case 0x7424: case 0x743f: return {gfx1034,"gfx1034"};
        case 0x1681: return {gfx1035,"gfx1035"};
        case 0x164e: case 0x13c0: case 0x1506: return {gfx1036,"gfx1036"};
        default: return {};
        }
    }
    static_assert(Select(0x100273df).object==upload && Select(0x100273bf).object==gfx1030);
    static_assert(!Select(0x100273f0).object && !Select(0x10de73df).object && !Select(0).object);
    inline bool Native() { return !GetProcAddress(GetModuleHandleW(L"ntdll.dll"),"wine_get_version"); }

    struct Pipeline
    {
        ComPtr<ID3D12RootSignature> root;
        ComPtr<ID3D12PipelineState> pso;
        HRESULT Create(ID3D12Device* dev,const unsigned char* object, size_t bytes)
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
            hr=dev->CreateRootSignature(0,rootBlob,sizeof(rootBlob),IID_PPV_ARGS(&root));
            if (FAILED(hr)) return hr;
            if (!root) return E_FAIL;
            AmdExtD3DPipelineElfInfo info{};
            info.type=AmdExtD3DStructPipelineElf;
            info.threadsPerGroup={256,1,1};
            info.pElfBinary=object;
            info.elfSizeInBytes=bytes;
            hr=ext->CreateComputePipelineFromElf(&info,IID_PPV_ARGS(&pso));
            return SUCCEEDED(hr) && !pso ? E_FAIL : hr;
        }
    };
    // The PAL network root spills 48 DWORDs. The first 16 are constants,
    // followed by the eight storage descriptors of the port's SPIR-V layout.
    struct Args
    {
        UINT words[48]{};
        bool Add(UINT slot,ID3D12Resource* buffer)
        {
            const auto va=buffer->GetGPUVirtualAddress(), bytes=buffer->GetDesc().Width;
            if (!va || (va>>48) || !bytes || bytes>UINT_MAX || slot>=8) return false;
            auto p=words+16+slot*4;
            p[0]=UINT(va); p[1]=UINT(va>>32); p[2]=UINT(bytes);
            // GFX10.3 raw buffer: XYZW, 32_FLOAT, RESOURCE_LEVEL, OOB_SELECT_RAW.
            p[3]=0x31016FACu;
            return true;
        }
        bool Set(const UINT* k,ID3D12Resource* src,ID3D12Resource* weights,ID3D12Resource* params,ID3D12Resource* dst)
        {
            memcpy(words,k,12*sizeof(UINT));
            return Add(1,src) && Add(2,weights) && Add(3,params) && Add(4,dst);
        }
    };

    // The GPU reads this table via its embedded VA. Never overwrite a table
    // after recording, even if options change between submissions.
    using Buffers = ID3D12Resource*[4];
    struct Direct
    {
        Args args;
        ComPtr<ID3D12Resource> table;
        Pipeline pipeline;

        // These are committed buffers. Holding them prevents pointer reuse
        // and keeps the immutable VA table valid while commands are in flight.
        ComPtr<ID3D12Resource> bound[4];
        void Retain(const Buffers& buffers)
        {
            for (UINT i = 0; i < 4; ++i)
                bound[i] = buffers[i];
        }
        bool Matches(const UINT (&words)[12], UINT groups, const Buffers& buffers) const
        {
            if (args.words[12] != groups || std::memcmp(args.words, words, sizeof(words)) != 0)
                return false;
            for (UINT i = 0; i < 4; ++i)
                if (bound[i].Get() != buffers[i])
                    return false;
            return true;
        }

        HRESULT Init(ID3D12Device* device, Target target, const Args& values, ComPtr<ID3D12Resource> buffer)
        {
            if (!target.object) return DXGI_ERROR_UNSUPPORTED;
            if (!buffer) return E_OUTOFMEMORY;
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
            alignas(256) unsigned char object[sizeof(upload)];
            memcpy(object,target.object,sizeof(object));
            const UINT lo=UINT(addr),hi=UINT(addr>>32);
            memcpy(object+Lo,&lo,4);
            memcpy(object+Hi,&hi,4);
            for (UINT j=0;j<8;j++) object[Hash+j]^=static_cast<unsigned char>(addr>>(8*j));
            return pipeline.Create(device,object,sizeof(object));
        }
    };
}
