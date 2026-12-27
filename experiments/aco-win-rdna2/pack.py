"""Offline only. Build PAL objects for PSO import, never submit GPU work.
PAL network argument convention as in Overclockers/XeFG-Native-ACO (GPL-3.0).
"""
from pathlib import Path
import hashlib, json, msgpack, os, re, struct, subprocess as sp

here = Path(__file__).resolve().parent
lab = (here/'../../obj/aco').resolve()
assert not Path('/dev/dri').exists()
header = (here/'../../src/shaders/tuned/TunedNetworksDxil.h').read_text()
dxil = bytes(map(int,re.findall(r'\d+',header.split('TunedRefineConvDxil[] = {')[1].split('}')[0])))
assert dxil[:4]==b'DXBC' and b'RTS0' in dxil and len(dxil)==struct.unpack_from('<I',dxil,24)[0]
def blob(name, buf):
    return 'alignas(256) static constexpr unsigned char '+name+'[] = {\n'+ \
        '\n'.join(','.join(map(str,buf[i:i+32]))+',' for i in range(0,len(buf),32))+'\n};\n'
out = blob('dxil',dxil)
def key(buf):
    return struct.unpack('<QQ',hashlib.sha256(buf).digest()[:16])

# PAL s6 = spill table, indices 4-15 contain the push words and 20-51
# contain the descriptor set. 16 user SGPRs followed by XYZ and TG_SIZE.
# The ACO body uses s3 for the high address, s4/s5 for the low pointers.
# Keep this isolated until the driver accepts the ELF and the ABI is tested.
entry = """
.text
.p2align 8
.globl _amdgpu_cs_main
.type _amdgpu_cs_main,@function
_amdgpu_cs_main:
    s_getpc_b64 s[0:1]
    s_nop 2
    s_sext_i32_i16 s3, s1
    s_add_u32 s4, s6, 80
    s_add_u32 s5, s6, 16
    s_mov_b32 s6, s16
    s_mov_b32 s7, s17
    s_mov_b32 s8, s19
    s_nop 2
    .incbin "body.bin"
.size _amdgpu_cs_main, .-_amdgpu_cs_main
.fill 64,4,0xbf9f0000
.section .note,"",@note
.p2align 2
.incbin "pal.note"
"""
for chip,arch in [(21,1030),(22,1031),(23,1032),(24,1034)]:
    target='gfx'+str(arch)
    d=lab/target
    d.mkdir(exist_ok=True)
    env=dict(os.environ,LD_PRELOAD=str(lab/'compiler-device.so'),VK_DRIVER_FILES=str(lab/'icd.json'),
             AMDGPU_GPU_ID='navi'+str(chip),MESA_SHADER_CACHE_DISABLE='true',VK_LOADER_LAYERS_DISABLE='~implicit~',
             XEFG_EXPORT='1',NO_DISPATCH='1',RADV_DEBUG='shaders')
    with (d/'err').open('wb') as err:
        device=sp.check_output([lab/'compile'],cwd=d,env=env,stderr=err)
    assert ('NAVI'+str(chip)).encode() in device,device
    assert (d/'refine.spv').read_bytes()==(lab/'refine.spv').read_bytes()
    c=json.loads((d/'config.json').read_text())
    code=(d/'body.bin').read_bytes()
    assert (c['wave'],c['user_sgprs'],c['input_sgprs'],c['lds'])==(32,6,9,12288)
    assert len(code)==c['code_bytes'] and c['exec_bytes']>0 and not (c['scratch']|c['spills']|c['symbols_bytes'])
    assert code[:16].hex()=='8e1b83be050380be030381be030385be'
    unused=0xffffffff
    mapping=[unused]*2+[52,53,54,55,0x10000002]+[unused]*25
    hw={'.entry_point_symbol':'_amdgpu_cs_main','.sgpr_count':c['sgprs'],'.vgpr_count':c['vgprs'],
        '.vgpr_count_max':c['vgprs'],'.lds_size':c['lds'],'.scratch_memory_size':0,
        '.frontend_stack_size':0,'.backend_stack_size':0,'.uses_uavs':True,'.writes_uavs':True,
        '.uses_append_consume':False,'.orig_threadgroup_dimensions':[256,1,1],
        '.unused_imm_const':[0,0xffff0000,unused,unused],'.wavefront_size':32,
        '.user_data_reg_map':mapping,'.threadgroup_dimensions':[256,1,1],'.float_mode':c['float_mode'],
        '.fp16_overflow':False,'.ieee_mode':bool(c['rsrc1']&(1<<23)),'.dynamic_vgpr_saved_count':0,
        '.wgp_mode':bool(c['wgp']),'.mem_ordered':bool(c['ordered']),'.forward_progress':False,
        '.wg_round_robin':False,'.user_sgprs':16,'.excp_en':0,'.scratch_en':False,
        '.trap_present':False,'.shared_vgpr_cnt':0,'.waves_per_se':0}
    p={'.type':'Cs','.resource_hash':12320851042866244097,'.spill_threshold':4,'.user_data_limit':56,
       '.shaders':{'.compute':{'.api_shader_hash':key((d/'refine.spv').read_bytes()),
                               '.hardware_mapping':['.cs'],'.shader_subtype':'Unknown'}},
       '.hardware_stages':{'.cs':hw},'.registers':{11840+i:mapping[i] for i in range(2,7)},
       '.compute_registers':{'.tidig_comp_cnt':0,'.tgid_x_en':True,'.tgid_y_en':True,'.tgid_z_en':True,
                             '.tg_size_en':True,'.dynamic_vgpr_en':False,'.x_interleave':0,'.y_interleave':0},
       '.api':'DX12'}
    p['.internal_pipeline_hash']=key(target.encode()+entry.encode()+code+msgpack.packb(p))
    note=msgpack.packb({'amdpal.version':[3,8],'amdpal.pipelines':[p]})
    (d/'pal.note').write_bytes(struct.pack('<III',7,len(note),32)+b'AMDGPU\0\0'+note+bytes(-len(note)%4))
    (d/'entry.s').write_text(entry)
    sp.run(['clang','-target','amdgcn-amd-amdpal','-mcpu='+target,'-c','entry.s','-o','refine.elf'],cwd=d,check=True)
    elf=(d/'refine.elf').read_bytes()
    assert code in elf and elf[7]==65 and elf[18]==224
    assert target in sp.check_output(['llvm-readelf','-h','refine.elf'],cwd=d,text=True)
    assert 'no relocations' in sp.check_output(['llvm-readelf','-r','refine.elf'],cwd=d,text=True)
    dis=sp.check_output(['llvm-objdump','-d','--mcpu='+target,'refine.elf'],cwd=d,text=True)
    assert 's_endpgm' in dis and 's_load_dwordx8' in dis
    print(target,len(elf),hex(elf[48]),hashlib.sha256(code).hexdigest()[:12])
    out+=blob(target,elf)
(lab/'payloads.h').write_text(out)
