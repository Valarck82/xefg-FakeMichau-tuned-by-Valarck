"""Generate the native DX12 objects of the networks' matrix kernels for RDNA 3 and 4 (src/aco/MatrixObjects.h). No GPU, nothing
is dispatched.

usage: matrix_objects.py <mesa patched with patch_mesa.py and built> [work directory]
The kernels are the port's own cooperative matrix ones (PortConv.comp, PortUNetConv.comp), compiled by ACO. An object is found by
the SPIR-V that the port runs on Vulkan, by the same name. How a machine code body gets into a PAL object for GFX11 and GFX12 (the
registers that a compute shader starts with, the metadata) follows Overclockers' XeFG-Native-ACO, experiments/native-aco
(https://github.com/Overclockers/XeFG-Native-ACO, GPLv3, a fork of FakeMichau's dlssg-to-xefg). None of its kernels are used."""
import hashlib, json, os, re, struct, subprocess as sp, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import msgpack

here = Path(__file__).resolve().parent
repo = here.parents[1]
shaders = repo / 'src/shaders'
mesa = Path(sys.argv[1]).resolve()
lab = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else repo / 'obj/aco/matrix'
lab.mkdir(parents=True, exist_ok=True)

# Chips of a family: Mesa's name, clang's, the machine in the ELF header
families = {
    'Rdna3': [('navi31', 'gfx1100', 0x41), ('navi32', 'gfx1101', 0x46), ('navi33', 'gfx1102', 0x47), ('phoenix', 'gfx1103_r1', 0x44)],
    'Rdna4': [('gfx1200', 'gfx1200', 0x48), ('gfx1201', 'gfx1201', 0x4e)],
}
clang_name = {'gfx1103_r1': 'gfx1103'}

# Every kernel in the headers: its source and defines, as build.py and build_unet_wmma.py wrote them down
source, alias = {}, {}
for name in ['PortCoop.h', 'PortCoopRdna3.h', 'tuned/TunedUNetWmma.h']:
    text = (shaders / name).read_text()
    for comp, defines, kernel in re.findall(r'// (Port\w+\.comp)((?: -D\w+=-?\d+)*)\nalignas\(4\) inline constexpr uint8_t (\w+)\[\]', text):
        source[kernel] = comp, defines.split()
    alias.update(re.findall(r'inline constexpr auto& (\w+) = (\w+);', text))


def layers(name, tables):
    """The layers 2 .. 7 of the flow nets, 1 .. 10 of the U-Net and its first one at 1/2, by the tables that their dispatches go by"""
    text = (shaders / name).read_text()
    rows = lambda table: [re.findall(r'\{ (\w+), sizeof', row) for row in text.split(table)[1].split('};')[0].splitlines() if 'sizeof' in row]
    convs, unet = rows(tables[0] + '[4][3] = {'), rows(tables[1] + '[3][12] = {')
    wanted = [*convs[0], *convs[2], *(k for size in unet for k in size[1:11]), tables[2]]
    return list(dict.fromkeys(alias.get(k, k) for k in wanted))


# The 4K one's tiles need more registers than there are here (27 of them went to memory): the 1440p kernel, src/aco/Matrix.h too
spills = {'PortConvCoopIn224Large'}
kernels = {
    'Rdna3': layers('PortCoopRdna3.h', ('PortCoopRdna3Convs', 'PortUNetCoopRdna3Layers', 'TunedUNetFirstCoopRdna3')),
    'Rdna4': [k for k in layers('PortCoop.h', ('PortCoopConvs', 'PortUNetCoopLayers', 'TunedUNetFirstCoop')) if k not in spills],
}

# As unet_objects.py's: the table's address, then the guards of its magic words and of the grid. GFX12 has the group's numbers in ttmp9 and
# ttmp7, where ACO's code reads them, and no register for them or for the subgroup's
entry = """
.text
.p2align 8
.globl _amdgpu_cs_main
.type _amdgpu_cs_main,@function
_amdgpu_cs_main:
    s_mov_b32 s5, 0x51a7c0de
    s_mov_b32 s3, 0x4dadbeef
    s_add_u32 s4, s5, 64

    s_mov_b32 s8, s5
    s_mov_b32 s9, s3
    s_load_b128 s[24:27], s[8:9], 0x30
    WAIT
    s_cmp_eq_u32 s25, 0x58544632
    s_cbranch_scc0 .Lstop
    s_cmp_eq_u32 s26, 0xBA75C819
    s_cbranch_scc0 .Lstop
    s_cmp_eq_u32 s27, 0x079EFACE
    s_cbranch_scc0 .Lstop
    GROUPS
    .incbin "body.bin"
.Lstop:
    s_endpgm
.size _amdgpu_cs_main, .-_amdgpu_cs_main
.fill 64,4,0xbf9f0000
.section .note,"",@note
.p2align 2
.incbin "pal.note"
"""
wait = {'Rdna3': 's_waitcnt lgkmcnt(0)', 'Rdna4': 's_wait_kmcnt 0'}
guard = """s_cmp_lt_u32 X, s24
    s_cbranch_scc0 .Lstop
    s_cmp_lt_u32 Y, BLOCKS
    s_cbranch_scc0 .Lstop
"""
lo, hi = bytes.fromhex('dec0a751'), bytes.fromhex('efbead4d')

# The metadata of the object that is known to import on RDNA 2 (DirectBlob.h)
reference = bytes(map(int, re.findall(r'\d+', (repo / 'src/aco/DirectBlob.h').read_text().split('upload[]={')[1].split('}')[0])))
at = next(i for i in range(0, len(reference) - 20, 4)
          if reference[i:i + 4] == b'\x07\0\0\0' and reference[i + 8:i + 19] == b'\x20\0\0\0AMDGPU\0')
note = reference[at + 20:at + 20 + struct.unpack_from('<I', reference, at + 4)[0]]

icd = lab / 'icd.json'
icd.write_text(json.dumps({'file_format_version': '1.0.1', 'ICD': {
    'api_version': '1.4.318', 'library_path': str(mesa / 'build/src/amd/vulkan/libvulkan_radeon.so')}}))
sp.run(['g++', '-O1', '-std=c++20', here / 'compile_null.cpp', '-o', lab / 'compile', '-lvulkan'], check=True)

# An invocation's elements are a matter of this Mesa's code (radv_nir_lower_cooperative_matrix.c), and they are the ones that PortMatrix.glsl
# describes. So the kernels don't ask for them, which would take a newer Mesa
glsl = lab / 'glsl'
glsl.mkdir(exist_ok=True)
for name in ['PortMatrix.glsl', 'PortConv.comp', 'PortUNetConv.comp']:
    text = (shaders / name).read_text().replace('#extension GL_EXT_cooperative_matrix_maintenance1 : require\n', '')
    text = re.sub(r'coopMatGetCoordinateEXT\(\w+, 0\)', 'uvec2(gl_SubgroupInvocationID / 16 * 8, gl_SubgroupInvocationID % 16)', text)
    assert 'CoordinateEXT(' not in text.replace('coopMatGetCoordinateEXT(m, i)', ''), name
    (glsl / name).write_text(text)


def spirv(kernel):
    comp, defines = source[kernel]
    path = glsl / (kernel + '.spv')
    sp.run(['glslangValidator', '-V', '--quiet', '--target-env', 'vulkan1.3', '-g0', '-I' + str(glsl), *defines, '-o', path, glsl / comp],
           check=True, stdout=sp.DEVNULL)
    sp.run(['spirv-opt', '-O', path, '-o', path], check=True)
    sp.run(['spirv-val', '--target-env', 'vulkan1.3', path], check=True)


def build(job):
    family, kernel, (chip, gfx, machine) = job
    defines = {k: int(v) for k, v in re.findall(r'-D(\w+)=(-?\d+)', ' '.join(source[kernel][1]))}
    threads, blocks = 32 * defines['WAVES'], defines['COUT'] // 16 // defines['NT']
    path = lab / gfx / kernel
    path.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, RADV_FORCE_FAMILY=chip, VK_DRIVER_FILES=str(icd), MESA_SHADER_CACHE_DISABLE='true',
               VK_LOADER_LAYERS_DISABLE='~implicit~')
    device = sp.run([lab / 'compile', glsl / (kernel + '.spv')], cwd=path, env=env, check=True, stdout=sp.PIPE, stderr=sp.DEVNULL).stdout
    assert chip.upper().encode() in device.upper(), device
    c = json.loads((path / 'config.json').read_text())
    body = (path / 'body.bin').read_bytes()
    assert c['wave'] == 32 and c['user_sgprs'] == 6 and not c['scratch'] and not c['spills'], (kernel, c)
    assert len(body) == c['code_bytes'] and c['sgprs'] <= 128 and c['vgprs'] <= 256

    old = family == 'Rdna3'
    if old:
        # X, Y and TG_SIZE, in that order: RADV has a register for each that the kernel reads
        assert c['input_sgprs'] in (8, 9), (kernel, c)
        groups = guard.replace('X', 's16').replace('Y', 's17') + '    s_mov_b32 s6, s16\n    s_mov_b32 s7, s17\n    s_mov_b32 s8, s19\n    s_nop 2'
    else:
        # RADV counts one for TG_SIZE where a kernel has several waves, which ACO's code takes from ttmp8
        assert c['input_sgprs'] in (6, 7), (kernel, c)
        groups = '    s_and_b32 s28, ttmp7, 0xffff\n    ' + guard.replace('X', 'ttmp9').replace('Y', 's28') + '    s_wait_alu 0'
    text = entry.replace('WAIT', wait[family]).replace('GROUPS', groups).replace('BLOCKS', str(blocks))
    ident = hashlib.sha256(b'matrix-' + gfx.encode() + kernel.encode() + text.encode() + body).digest()[:16]
    meta = msgpack.unpackb(note, strict_map_key=False)
    p = meta['amdpal.pipelines'][0]
    p['.hardware_stages']['.cs'].update({
        '.sgpr_count': 108, '.vgpr_count': c['vgprs'], '.vgpr_count_max': c['vgprs'], '.lds_size': c['lds'] * 512,
        '.wgp_mode': bool(c['wgp']), '.threadgroup_dimensions': [threads, 1, 1],
        '.orig_threadgroup_dimensions': [threads, 1, 1], '.float_mode': c['float_mode'],
        '.ieee_mode': False, '.mem_ordered': bool(c['ordered']) and old, '.user_sgprs': 16 if old else 9})
    p['.compute_registers']['.tg_size_en'] = old
    p['.internal_pipeline_hash'] = struct.unpack('>QQ', ident)
    p['.shaders']['.compute']['.api_shader_hash'] = struct.unpack('<QQ', ident)
    packed = msgpack.packb(meta)
    (path / 'pal.note').write_bytes(struct.pack('<III', 7, len(packed), 32) + b'AMDGPU\0\0' + packed + bytes(-len(packed) % 4))
    (path / 'entry.s').write_text(text)
    sp.run(['clang', '-target', 'amdgcn-amd-amdpal', '-mcpu=' + clang_name.get(gfx, gfx), '-c', 'entry.s', '-o', 'kernel.elf'], cwd=path, check=True)
    elf = (path / 'kernel.elf').read_bytes()
    assert elf[48] == machine and elf.count(body) == 1 and elf[:8] == reference[:8] and elf[18] == 224, (gfx, hex(elf[48]))
    assert len(elf) <= 24 * 1024, (kernel, len(elf)) # Binary::bytes
    assert b'no relocations' in sp.check_output(['llvm-readelf', '-r', 'kernel.elf'], cwd=path)
    assert elf.index(lo) == 260 and elf.index(hi) == 268
    for marker in (lo, hi, ident[:8]):
        assert elf.count(marker) == 1
    key = b'.api_shader_hash'
    assert elf.count(key) == 1
    api, internal = elf.index(key) + len(key) + 2, elf.index(ident[:8])
    assert elf[api - 2:api] == b'\x92\xcf' and elf[internal - 2:internal] == b'\x92\xcf'
    return dict(elf=elf, body=body, api=api, hash=internal, machine=machine, threads=threads, blocks=blocks, config=c)


if __name__ == '__main__':
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        list(pool.map(spirv, dict.fromkeys(k for names in kernels.values() for k in names)))
        jobs = [(family, kernel, chip) for family, names in kernels.items() for kernel in names for chip in families[family]]
        objects = dict(zip([(f, k, c[1]) for f, k, c in jobs], pool.map(build, jobs)))

    numbers = lambda b: ','.join(map(str, b))
    out = ['// Generated by experiments/aco-win-rdna2/matrix_objects.py.', '#pragma once', '#include "FlowObjects.h"', 'namespace Aco22 {']
    tables = []
    for family, names in kernels.items():
        images = []
        for kernel in names:
            # Between chips only the machine and the two hashes differ, or the code does too (another number of registers): then the
            # chips have copies of their own
            groups = []
            for _, gfx, _ in families[family]:
                o = objects[family, kernel, gfx]
                for group in groups:
                    first = group[0]
                    clone = bytearray(first['elf'])
                    clone[48] = o['machine']
                    for at in (first['api'], first['hash']):
                        clone[at:at + 17] = o['elf'][at:at + 17]
                    if clone == o['elf']:
                        group.append(o)
                        break
                else:
                    groups.append([o])
            for n, group in enumerate(groups):
                first = group[0]
                elf, a, h, name = first['elf'], first['api'], first['hash'], f'Matrix{family}{kernel}{n or ""}'
                out.append(f'inline constexpr unsigned char {name}[] = {{')
                out += [numbers(elf[i:i + 32]) + ',' for i in range(0, len(elf), 32)] + ['};']
                targets = ', '.join(f'{{ {o["machine"]}, {{{numbers(o["elf"][a:a + 17])}}}, {{{numbers(o["elf"][h:h + 17])}}} }}' for o in group)
                images.append(f'    {{ {kernel}, {first["threads"]}, {first["blocks"]}, {{ {name}, sizeof({name}), {a}, {h}, {{ {targets} }} }} }},')
            c = first['config']
            print(f'{family} {kernel:36} {first["threads"]:4} threads {first["blocks"]:2} blocks {len(elf):6} bytes {c["vgprs"]:4} VGPRs '
                  f'{c["lds"] * 512:6} LDS {len(groups)} copies')
        tables += [f'inline constexpr UNetObject {family}Objects[] = {{', *images, '};']
    out += ['// spirv: the same kernel for Vulkan, which says what it computes and its groups', *tables, '}']
    (repo / 'src/aco/MatrixObjects.h').write_text('\n'.join(out) + '\n')
    print(len(objects), 'PAL objects,', (repo / 'src/aco/MatrixObjects.h').stat().st_size, 'bytes of header')
