"""Build a CPU-only, compilation-only RADV/ACO tool under an isolated output directory.

For Mesa 78fd465 with an existing Meson RADV build. No changes to Mesa or the
installed driver. The extra descriptor address word is based on the ABI used by
Overclockers/XeFG-Native-ACO, experiments/native-aco/mesa.py. GPL-3.0.
"""
from pathlib import Path
import json, shlex, subprocess as sp, sys

mesa, out = (Path(v).resolve() for v in sys.argv[1:])
out.mkdir(exist_ok=True, parents=True)
build = mesa/'build'
lib = 'src/amd/vulkan/libvulkan_radeon.so'
commands = json.loads((build/'compile_commands.json').read_text())
link = shlex.split(sp.check_output(['ninja','-t','commands',lib],cwd=build,text=True).splitlines()[-1])
assert link[1:3] == ['-o',lib]
link[2] = str(out/'offline-radv.so')

def patch(text, old, new):
    if text.count(old)!=1: raise ValueError('Unexpected Mesa version at '+old)
    return text.replace(old,new)

def obj(path, text=None, replace=False):
    ref = path.name if replace else 'radv_shader.c'
    row, = [e for e in commands if e['file'].endswith('/'+ref)]
    cmd = shlex.split(row['command'])
    dest = out/(path.name+'.o')
    if replace:
        link[link.index(cmd[cmd.index('-o')+1])] = str(dest)
    base = cmd[:cmd.index('-MD')]
    if text is not None:
        refpath = out/path.name
        refpath.write_text(text)
    else:
        refpath = path
    sp.run([*base,'-I'+str(path.parent),'-I'+str(mesa/'src/amd/drm-shim'),
            '-O1','-c',refpath,'-o',dest],cwd=build,check=True)
    return dest

# CPU compiler targets only. Select the chip family with its external revision.
# Topology is the stock Mesa Navi 21 mock, never used to predict performance.
src = mesa/'src'
devices = src/'amd/common/amdgpu_devices.c'
db = devices.read_text()
start = db.index('.name = "navi21"')
end = db.index('.name = ',start+12)
mocks = [db[start:end]]
for chip,pci,rev in [('navi22','73df','33'),('navi23','73ff','3d'),('navi24','743f','47')]:
    mock = db[start:end].replace('navi21',chip).replace('CHIP_NAVI21','CHIP_'+chip.upper())
    mock = patch(mock,'.device_id = 0x73bf','.device_id = 0x'+pci)
    mocks.append(patch(mock,'.external_rev = 0x29','.external_rev = 0x'+rev))
objs=[obj(devices,db[:start]+''.join(mocks)+db[end:])]
for path in ['drm-shim/drm_shim.c','drm-shim/device.c','amd/drm-shim/amdgpu_noop_drm_shim.c']:
    objs.append(obj(src/path))
sp.run(['cc','-shared','-o',out/'compiler-device.so',*objs,'src/util/libmesa_util.a',
        '-ldrm','-ldl','-lm','-pthread','-Wl,-z,defs'],check=True,cwd=build)
vk=src/'amd/vulkan'
for name in ('radv_shader_args.c','nir/radv_nir_lower_descriptors.c','radv_shader.c'):
    path=vk/name
    s=path.read_text()
    if name.startswith('nir'):
        s=patch(s,'nir_imm_int(b, state->address32_hi)','get_scalar_arg(b, 1, state->args->descriptors[15])')
    elif name=='radv_shader_args.c':
        s=patch(s,'if (!info->inline_push_constant_mask)','if (info->stage == MESA_SHADER_COMPUTE || !info->inline_push_constant_mask)')
        s=patch(s,'uint32_t mask = info->desc_set_used_mask;',"""
            RADV_ADD_NULL_ARG(state, AC_ARG_SGPR, 1, AC_ARG_VALUE);
            RADV_ADD_ARRAY_ARG(state, AC_ARG_SGPR, 1, AC_ARG_VALUE, descriptors, 15);
            state->args->num_user_sgprs += 2;
            uint32_t mask = info->desc_set_used_mask;""")
    else:
        pos=s.index('   return binary;',s.index('if (!radv_postprocess_binary_config(compiler_info, binary, args))'))
        s=s[:pos]+(Path(__file__).parent/'dump.inc').read_text()+s[pos:]
    obj(path,s,True)
sp.run(link,cwd=build,check=True)
icd=json.loads((build/'src/amd/vulkan/radeon_devenv_icd.x86_64.json').read_text())
icd['ICD']['library_path']=str(out/'offline-radv.so')
(out/'icd.json').write_text(json.dumps(icd))
