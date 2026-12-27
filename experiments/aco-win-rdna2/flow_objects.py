"""Generate native DX12 flow objects after direct_targets.py. Requires the same CPU-only compiler environment."""
import sys
from pathlib import Path
import re,os,json,subprocess as sp,struct,hashlib,msgpack,csv
assert not Path('/dev/dri').exists()
exp=Path(__file__).resolve().parent
repo=exp.parents[1]
lab=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else repo/'obj/aco'
base=lab/'gfx1031'
source=(exp/'direct_targets.py').read_text()
entry=source.split('entry = """')[1].split('"""')[0]
asm=(base/'entry.s').read_text()
raw=(base/'pal.note').read_bytes()
proof=lab/'flow'
proof.mkdir(exist_ok=True)
targets=[('navi21',0x36),('navi22',0x37),('navi23',0x38),('vangogh',0x39),('navi24',0x3e),('rembrandt',0x3d),('raphael_mendocino',0x45)]
kernels={'TunedRefineConv':(256,4,False,64,64),'AcoRefine':(64,4,False,64,64),'AcoCoarseSmall':(96,14,False,32,224),'AcoCoarseMedium':(96,28,True,32,224),'AcoCoarseLarge':(192,14,False,64,224)}
spvs={}
for fn in ['AcoRdna2.h','TunedNetworks.h']:
    h=(repo/'src/shaders/tuned'/fn).read_text()
    for name,words in re.findall(r'uint8_t (\w+)\[\] = \{([^}]+)',h):
        if name in kernels: spvs[name]=bytes(map(int,words.strip().rstrip(',').split(',')))
assert set(kernels)==set(spvs)
# Same compiler-only pipeline and descriptors as in experiments/aco-win-rdna2.
code=(exp/'compile.cpp').read_text()
code=code[:code.index(' const auto& conv=')]+code[code.index(' vector<Binding>'):]
(proof/'offline.cpp').write_text(code.replace('#include "../../src/shaders/tuned/TunedNetworks.h"',''))
sp.run(['g++','-O1','-std=c++20','-I',exp,proof/'offline.cpp','-o',proof/'compile','-lvulkan'],check=True)
rows=[]
for name,(threads,blocks,inv,pixels,channels) in kernels.items():
    e=entry.replace('s_cmp_lt_u32 s17, 4',f's_cmp_lt_u32 s17, {blocks}')
    if inv: e=e.replace('s_cmp_lt_u32 s16, s27','s_cmp_lt_u32 s16, 28').replace('s_cmp_lt_u32 s17, 28','s_cmp_lt_u32 s17, s27')
    src=asm[:asm.index('    s_getpc')]+e+asm[asm.index('.size'):]
    for ix,(chip,machine) in enumerate(targets):
        gfx=f'gfx103{ix}'
        path=proof/gfx/name
        path.mkdir(parents=True,exist_ok=True)
        (path/'refine.spv').write_bytes(spvs[name])
        sp.run(['spirv-val','--target-env','vulkan1.3','refine.spv'],cwd=path,check=True)
        env=dict(os.environ,LD_PRELOAD=str(lab/'compiler-device.so'),VK_DRIVER_FILES=str(lab/'icd.json'),AMDGPU_GPU_ID=chip,
            MESA_SHADER_CACHE_DISABLE='true',VK_LOADER_LAYERS_DISABLE='~implicit~',XEFG_EXPORT='1',NO_DISPATCH='1',RADV_DEBUG='shaders')
        with (path/'log').open('wb') as log:
            gpu=sp.check_output([proof/'compile'],cwd=path,env=env,stderr=log)
        assert chip.upper().encode() in gpu
        c=json.loads((path/'config.json').read_text())
        body=(path/'body.bin').read_bytes()

        assert (c['wave'],c['user_sgprs'],c['input_sgprs'])==(32,6,9)
        assert not (c['scratch']|c['spills']|c['symbols_bytes']) and len(body)==c['code_bytes']
        assert body[:16].hex()=='8e1b83be050380be030381be030385be', (name,body[:16].hex())
        log=(path/'log').read_text()
        assert f'workgroup_size: {threads}, 1, 1' in log
        meta=msgpack.unpackb(raw[20:20+struct.unpack_from('<I',raw,4)[0]],strict_map_key=False)
        p=meta['amdpal.pipelines'][0]
        hw=p['.hardware_stages']['.cs']
        hw.update({'.sgpr_count':c['sgprs'],'.vgpr_count':c['vgprs'],'.vgpr_count_max':c['vgprs'],'.lds_size':c['lds'],'.wgp_mode':bool(c['wgp']),
            '.threadgroup_dimensions':[threads,1,1],'.orig_threadgroup_dimensions':[threads,1,1],'.float_mode':c['float_mode'],
            '.ieee_mode':bool(c['rsrc1']&(1<<23)),'.mem_ordered':bool(c['ordered'])})
        key=b'upload' if ix==1 else b'upload-'+gfx.encode()
        ident=hashlib.sha256(key+e.encode()+body).digest()[:16]
        p['.internal_pipeline_hash']=struct.unpack('>QQ',ident)
        p['.shaders']['.compute']['.api_shader_hash']=struct.unpack('<QQ',ident)
        note=msgpack.packb(meta)
        (path/'pal.note').write_bytes(struct.pack('<III',7,len(note),32)+b'AMDGPU\0\0'+note+bytes(-len(note)%4))
        (path/'entry.s').write_text(src)
        sp.run(['clang','-target','amdgcn-amd-amdpal','-mcpu='+gfx,'-c','entry.s','-o','kernel.elf'],cwd=path,check=True)
        elf=(path/'kernel.elf').read_bytes()
        assert elf[48]==machine and elf.count(body)==1
        assert 'no relocations' in sp.check_output(['llvm-readelf','-r','kernel.elf'],cwd=path,text=True)
        dis=sp.check_output(['llvm-objdump','-d','--mcpu='+gfx,'kernel.elf'],cwd=path,text=True)
        (path/'dis').write_text(dis)
        assert 's_endpgm' in dis and '<unknown>' not in dis and ('s_barrier' in dis)==bool(c['lds'])
        for marker in [bytes.fromhex('dec0a751'),bytes.fromhex('efbead4d'),ident[:8]]:assert elf.count(marker)==1
        # Derive guards from what was assembled, not the source.
        guards=re.findall(r's_cmp_lt_u32\s+s(16|17),\s*(s27|\d+)',dis)
        assert guards[:2]==[('16',str(blocks) if inv else 's27'),('17','s27' if inv else str(blocks))],guards[:2]
        if name=='TunedRefineConv':assert elf==(lab/'auto'/gfx/'auto.elf').read_bytes()
        rows.append(dict(gfx=gfx,name=name,threads=threads,pixels=pixels,blocks=blocks,flipped=inv,VGPR=c['vgprs'],lds=c['lds'],wgp=c['wgp'],object=len(elf),hash_offset=elf.index(ident[:8]),addr_offset=elf.index(bytes.fromhex('dec0a751'))))
    print(name,rows[-1],flush=True)
with (proof/'pal.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
print(len(rows),'PAL objects passed.')


# Keep one copy of each common instruction stream. Only the ELF machine and two
# 17-byte hash fields differ. Reject any other discrepancy, including padding.
def numbers(b):
    return ','.join(map(str,b))

out=['// Generated by experiments/aco-win-rdna2/flow_objects.py.',
     '#pragma once', 'namespace Aco22 {',
     'struct FlowTarget { unsigned char machine, api[17], internal[17]; };',
     'struct FlowImage { const unsigned char* data; unsigned bytes, api, hash; FlowTarget targets[7]; };']
images=[]
for name in list(kernels)[1:]:
    objects=[(proof/f'gfx103{i}'/name/'kernel.elf').read_bytes() for i in range(len(targets))]
    ref=objects[1]
    for elf in objects:
        assert len(elf)==len(ref)
        assert elf.index(bytes.fromhex('dec0a751'))==260 and elf.index(bytes.fromhex('efbead4d'))==268
    hashpos=next(row['hash_offset'] for row in rows if row['name']==name)
    key=b'.api_shader_hash'
    assert ref.count(key)==1
    start=ref.index(key)+len(key)+2
    assert ref[start-2:start]==b'\x92\xcf' and ref[hashpos-2:hashpos]==b'\x92\xcf'
    out.append('inline constexpr unsigned char Flow'+name+'[] = {')
    out.extend(numbers(ref[n:n+32])+',' for n in range(0,len(ref),32))
    out.append('};')
    images.append(f'    {{ Flow{name}, sizeof(Flow{name}), {start}, {hashpos}, {{')
    for elf in objects:
        clone=bytearray(ref)
        clone[48]=elf[48]
        for idx in (start,hashpos):
            clone[idx:idx+17]=elf[idx:idx+17]
        assert clone==elf
        images.append('        { '+str(elf[48])+', {'+numbers(elf[start:start+17])+'}, {'+numbers(elf[hashpos:hashpos+17])+'} },')
    images.append('    } },')
out.extend(['inline constexpr FlowImage FlowImages[] = {',*images,'};','}'])
(repo/'src/aco/FlowObjects.h').write_text('\n'.join(out)+'\n')
