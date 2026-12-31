"""Generate the native DX12 objects of Overclockers' network kernels for RDNA 3 and 4 (src/aco/OverclockersObjects.h). No GPU, nothing
is dispatched.

usage: overclockers_objects.py <mesa patched with patch_mesa.py and built> [work directory]
The kernels are src/aco/overclockers, from Overclockers' XeFG-Native-ACO (https://github.com/Overclockers/XeFG-Native-ACO, GPLv3,
derived from FakeMichau's dlssg-to-xefg). So are, from its experiments/native-aco: adapt() and the variants' defines (rdna3/build.py and
build.py), and how a machine code body gets into a PAL object and finds its arguments there (pal.py, rdna3/build.py)."""
import hashlib, json, os, re, struct, subprocess as sp, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import msgpack

here = Path(__file__).resolve().parent
repo = here.parents[1]
sources = repo / 'src/aco/overclockers'
mesa = Path(sys.argv[1]).resolve()
lab = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else repo / 'obj/aco/overclockers'
lab.mkdir(parents=True, exist_ok=True)

# Chips of a family: Mesa's name, clang's, the machine in the ELF header
families = {
    'Rdna3': [('navi31', 'gfx1100', 0x41), ('navi32', 'gfx1101', 0x46), ('navi33', 'gfx1102', 0x47), ('phoenix', 'gfx1103_r1', 0x44)],
    'Rdna4': [('gfx1200', 'gfx1200', 0x48), ('gfx1201', 'gfx1201', 0x4e)],
}
clang_name = {'gfx1103_r1': 'gfx1103'}

# Name in Overclockers.h: Overclockers' resource number, source, defines, descriptor sets, families. Set 0 has the port's buffers, 1 to 4
# are the root signature's tables with XeFG's own descriptors
both, new, old = ('Rdna3', 'Rdna4'), ('Rdna4',), ('Rdna3',)
refine = '-DCIN=64 -DCOUT=64 -DSTEP=1 -DPACK=4 -DROWS=1'
kernels = {
    'CoarseIn': (541, 'input_window', '', (0, 1), both),
    'CoarseDown': (505, 'flow_patch', '-DINPUT_BLOCKS=7 -DSTRIDE=2', (0,), both),
    'CoarseScatter': (679, 'flow_patch', '-DCOLUMN_PATCH=1 -DSCATTER_INPUT=1', (0,), new),
    'CoarseRows': (653, 'stripe_conv', '-DCIN=224 -DCOUT=224 -DLOWER=-128 -DROWS=4 -DFLOW=1 -DCOLUMN_LOAD=1', (0,), both),
    'CoarseHead': (542, 'head_reduce', '', (0, 4), both),
    'RefineIn': (543, 'input_window', '-DREFINE=1', (0, 1, 2), both),
    'RefineDown': (592, 'channel_conv', '-DCIN=32 -DCOUT=64 -DSTEP=2 -DPACK=4 -DROWS=1', (0,), both),
    'RefineColumns': (654, 'channel_conv', refine + ' -DCOLUMN_LOAD=1', (0,), both),
    'RefineFused': (618, 'channel_conv', refine + ' -DFUSE_HEAD=1', (0, 1, 2, 4), both),
    'RefineHead': (599, 'refine_output', '', (0, 1, 2, 4), both),
    'Pool0Parity': (672, 'pool_stripe', '-DCIN=16 -DCOUT=16 -DIMAGE=1 -DCOLUMN_LOAD=1 -DPARITY_LDS=1', (0, 1), new),
    'Pool1Direct': (676, 'pool_stripe', '-DCIN=16 -DCOUT=32 -DCOLUMN_LOAD=1 -DDIRECT_BUFFER=1', (0,), new),
    'Pool2Direct': (677, 'pool_pairs', '-DCIN=32 -DCOUT=64 -DCOLUMN_LOAD=1 -DDIRECT_BUFFER=1', (0,), new),
    'Pool3Direct': (678, 'pool_pairs', '-DCIN=64 -DCOUT=128 -DCOLUMN_LOAD=1 -DDIRECT_BUFFER=1', (0,), new),
    'Pool0': (645, 'pool_stripe', '-DCIN=16 -DCOUT=16 -DIMAGE=1 -DCOLUMN_LOAD=1', (0, 1), both),
    'Pool1': (646, 'pool_stripe', '-DCIN=16 -DCOUT=32 -DCOLUMN_LOAD=1', (0,), both),
    'Pool2': (647, 'pool_pairs', '-DCIN=32 -DCOUT=64 -DCOLUMN_LOAD=1', (0,), both),
    'Pool3': (648, 'pool_pairs', '-DCIN=64 -DCOUT=128 -DCOLUMN_LOAD=1', (0,), both),
    'Conv4': (641, 'stripe_conv', '-DCIN=128 -DCOUT=64 -DLOWER=0 -DROWS=4 -DCOLUMN_LOAD=1', (0,), both),
    'Conv6': (642, 'stripe_conv', '-DCIN=64 -DCOUT=32 -DLOWER=-128 -DROWS=4 -DCOLUMN_LOAD=1', (0,), both),
    'Conv8': (643, 'stripe_conv', '-DCIN=32 -DCOUT=16 -DLOWER=-128 -DROWS=4 -DCOLUMN_LOAD=1', (0,), both),
    'Conv10': (644, 'stripe_conv', '-DCIN=16 -DCOUT=16 -DLOWER=-128 -DROWS=4 -DCOLUMN_LOAD=1', (0,), both),
    **{f'Up{layer}': (number, 'decoder_cells', f'-DCHANNELS={channels} -DCOLUMN_LOAD=1 -DBLEND_SHIFT=1 -DPADDED_READS=1', (0,), both)
       for layer, number, channels in ((5, 669, 64), (7, 670, 32), (9, 671, 16))},
    'TailRows': (681, 'tail_low_tile', '-DCACHE_COLUMNS=32 -DCOLUMN_LOAD=1 -DBLEND_SHIFT=1 -DPADDED_READS=1 -DREUSE_INPUT_ROWS=1', (0, 1, 4), new),
    'TailInterior': (680, 'tail_low_tile', '-DCACHE_COLUMNS=32 -DCOLUMN_LOAD=1 -DBLEND_SHIFT=1 -DPADDED_READS=1 -DINTERIOR_TILES=1', (0, 1, 4), both),
    # The last layer and the composition in one, their resource 793. Its tables are ComposeTables
    'TailCompose': (793, 'tail_compose', '-DCACHE_COLUMNS=16 -DTILE_HEIGHT=8 -DCOLUMN_LOAD=1 -DBLEND_SHIFT=1 -DPADDED_READS=1 -DINTERIOR_TILES=1',
                    tuple(range(1, 11)), both),
}
# XeFG's descriptors take 32 bytes each in its heap, a buffer's too, of which RADV's take 16: two for one
ComposeTables, ComposePush = 'b,i,t,b,bbb,ts,t,t,t,tt', 160


def change(text, a, b):
    assert text.count(a) == 1, a
    return text.replace(a, b)


def adapt(name, src):
    """rdna3/build.py's: RDNA 3's halves of a wave hold a matrix's elements another way"""
    if name == 'flow_patch':
        src = change(src, 'uvec2 bytes=windowData[halfWave][span*span*b+corner];', 'uvec4 bytes=pairWords(windowData[halfWave][span*span*b+corner]);')
        src = change(src, 'i<8;i++)\n                pixels[i]=int8_t(bytes[i/4]', 'i<P0_COUNT;i++)\n                pixels[i]=int8_t(bytes[(i+P0_START)/4]')
    if name == 'input_window':
        src = change(src, 'dw<2;dw++)', 'dw<P0_COUNT/4;dw++)')
        src = change(src, '4*step+2*(lane/16)+dw', '4*step+P0_START/4+dw')
    if name == 'refine_output':
        src = change(src, 'for(uint i=0;i<8;i++) {', 'for(uint i=0;i<P0_COUNT;i++) {')
        src = change(src, 'A filterTile; B inputTile;', 'A filterTile; B inputTile;\n        uvec4 weights16=pairWords(w), last16=pairWords(v), skip16=pairWords(s);')
        for a, b in [('w', 'weights16'), ('v', 'last16'), ('s', 'skip16')]:
            assert src.count(f'byteOf({a},i)') == (1 if a == 'w' else 2)
            src = src.replace(f'byteOf({a},i)', f'byteOf({b},i+P0_START)')
        src = change(src, 'int byteOf(uvec2 words', 'int byteOf(uvec4 words')
    if name == 'channel_conv':
        src = change(src, 'B b;\n#ifdef UNPACK_BYTES', 'B b;\n    uvec4 full=pairWords(v);\n#ifdef UNPACK_BYTES')
        src = change(src, 'j<8;j++) b[j]=int8_t(v[j/4]', 'j<P0_COUNT;j++) b[j]=int8_t(full[(j+P0_START)/4]')
        # The integer head's weights too, which that build doesn't have for RDNA 3 (it fuses the one in halves)
        src = change(src, '            A h;\n            [[unroll]] for(uint j=0;j<8;j++) h[j]=int8_t(coeffWords[j/4]',
                     '            A h;\n            uvec4 allCoeff=pairWords(coeffWords);\n            [[unroll]] for(uint j=0;j<P0_COUNT;j++) h[j]=int8_t(allCoeff[(j+P0_START)/4]')
    patterns = {
        'flow_patch': r'(total)\[(i)\]', 'input_window': r'(total)\[(j)\]', 'refine_output': r'(sums)\[(j|4\+j)\]',
        'channel_conv': r'(sums\[o\]\[r\]|headSum)\[(j(?:\+4)?)\]', 'stripe_conv': r'(sums\[r\])\[(j)\]',
        'decoder_cells': r'(sums\[r\])\[(j)\]', 'pool_stripe': r'(sums\[[0-3]\])\[(j)\]', 'pool_pairs': r'(sums\[o\]\[[0-3]\])\[(j)\]',
        'tail_low_tile': r'(sums\[r(?:\+j)?\])\[(i)\]', 'tail_compose': r'(sums\[r\])\[(i)\]',
    }
    if name in patterns:
        start = src.index('    uvec2 packed=uvec2(0);') if name == 'stripe_conv' else 0
        tail, n = re.subn(patterns[name], r'P0_READ(\1,\2)', src[start:])
        assert n, name
        src = src[:start] + tail
    else:
        assert 'coopmat<' not in src, name
    return change(src, '#version 460\n', '#version 460\n' + (sources / 'layout.glsl').read_text() + '\n') if 'coopmat<' in src else src


# The metadata that the driver's own compiler gives for their root signature: where a wave finds the tables and the rest
note = (sources / 'network-root.note').read_bytes()
note = note[20:20 + struct.unpack_from('<I', note, 4)[0]]
nop = {'Rdna3': 's_nop 2', 'Rdna4': 's_wait_alu 0'}

icd = lab / 'icd.json'
icd.write_text(json.dumps({'file_format_version': '1.0.1', 'ICD': {
    'api_version': '1.4.318', 'library_path': str(mesa / 'build/src/amd/vulkan/libvulkan_radeon.so')}}))
sp.run(['g++', '-O1', '-std=c++20', here / 'compile_null.cpp', '-o', lab / 'compile', '-lvulkan'], check=True)


def spirv(job):
    family, name = job
    _, source, defines, _, _ = kernels[name]
    path = lab / f'{family}{name}.comp'
    text = (sources / (source + '.comp')).read_text()
    # The port's own motion map, whose two images are declared there
    own = (repo / 'src/shaders/tuned/TunedMotionMap.glsl').read_text()
    text = text.replace('//MAP//\n', re.sub(r'layout\(.*\n', '', own))
    # GL_EXT_integer_dot_product needs a newer glslang: the same instruction, OpSDot
    text = text.replace('#extension GL_EXT_integer_dot_product : require\n', '''#extension GL_EXT_spirv_intrinsics : require
spirv_instruction(extensions=["SPV_KHR_integer_dot_product"], capabilities=[6018, 6019], id=4450) int packedDot(int a, int b, spirv_literal int format);
#define dotPacked4x8EXT(a, b) packedDot(a, b, 0)
''')
    path.write_text(adapt(source, text) if family == 'Rdna3' else text)
    spv = path.with_suffix('.spv')
    sp.run(['glslangValidator', '-V', '--quiet', '--target-env', 'vulkan1.3', '-Os', *defines.split(), path, '-o', spv], check=True, stdout=sp.DEVNULL)
    sp.run(['spirv-val', '--target-env', 'vulkan1.3', spv], check=True)


def build(job):
    family, name, (chip, gfx, machine) = job
    number, source, defines, sets, _ = kernels[name]
    path = lab / gfx / name
    path.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, RADV_FORCE_FAMILY=chip, VK_DRIVER_FILES=str(icd), MESA_SHADER_CACHE_DISABLE='true',
               VK_LOADER_LAYERS_DISABLE='~implicit~')
    tables = 'bbbb' if source in ('head_reduce', 'refine_output') or 'FUSE_HEAD' in defines or 'REFINE=1' in defines else 'tbbi'
    compose = name == 'TailCompose'
    arguments = [ComposeTables, str(ComposePush)] if compose else [','.join(tables)]
    device = sp.run([lab / 'compile', lab / f'{family}{name}.spv', *arguments], cwd=path, env=env, check=True, stdout=sp.PIPE, stderr=sp.DEVNULL).stdout
    assert chip.upper().encode() in device.upper(), device
    c = json.loads((path / 'config.json').read_text())
    body = (path / 'body.bin').read_bytes()
    # RADV's order: four registers of its own, a pointer for each set that is used, the push constants'
    user = 4 + len(sets) + 1
    assert c['wave'] == 32 and c['user_sgprs'] == user and not c['scratch'] and not c['spills'], (gfx, name, c)
    assert len(body) == c['code_bytes'] and c['sgprs'] <= 128 and c['vgprs'] <= 256, (gfx, name, c)

    # The incoming registers: s2 to s5 the four tables, s6 what the driver has spilled of the root signature: 16 bytes of its own, the 48
    # constants, of which the last 32 are set 0's descriptors
    lines = ['s_mov_b64 s[8:9], s[2:3]', 's_mov_b64 s[10:11], s[4:5]', 's_mov_b32 s12, s6', 's_getpc_b64 s[0:1]', nop[family],
             's_sext_i32_i16 s3, s1']
    if compose:
        # The tables after the fourth aren't in registers: they come after the 48 constants in what is spilled
        lines += ['s_mov_b64 s[20:21], s[8:9]', 's_mov_b64 s[22:23], s[10:11]', 's_mov_b32 s24, s12', 's_mov_b32 s25, s3', nop[family],
                  's_load_dwordx4 s[8:11], s[24:25], 224', 's_load_dwordx2 s[12:13], s[24:25], 240',
                  's_wait_kmcnt 0' if family == 'Rdna4' else 's_waitcnt lgkmcnt(0)', 's_mov_b64 s[4:5], s[20:21]', 's_mov_b64 s[6:7], s[22:23]']
    else:
        lines += [f's_mov_b32 s{4 + i}, s{7 + table}' if table else f's_add_u32 s{4 + i}, s12, 80' for i, table in enumerate(sets)]
    lines += [f's_add_u32 s{4 + len(sets)}, s{24 if compose else 12}, 16', nop[family]]
    text = sp.run(['glslangValidator', '-E', *defines.split(), lab / f'{family}{name}.comp'], check=True, stdout=sp.PIPE, text=True).stdout
    axes = 3 if re.search(r'gl_WorkGroupID\s*\.\s*z', text) else 2 if 'gl_WorkGroupID' in text else 1
    if family == 'Rdna3':
        # The group's numbers and TG_SIZE come after the 16 that PAL is told of, all of them. RADV has a register for each it reads
        extra = c['input_sgprs'] - user
        assert extra in (axes, axes + 1), (name, axes, c)
        lines += [f's_mov_b32 s{user + i}, s{16 + i}' for i in range(axes)] + ([f's_mov_b32 s{user + axes}, s19'] if extra > axes else [])
    else:
        assert c['input_sgprs'] in (user, user + 1), (name, c) # TG_SIZE, which ACO's code takes from ttmp8
    entry = '.text\n.p2align 8\n.globl _amdgpu_cs_main\n.type _amdgpu_cs_main,@function\n_amdgpu_cs_main:\n' + '\n'.join(lines) + \
        '\n.incbin "body.bin"\n.size _amdgpu_cs_main, .-_amdgpu_cs_main\n.fill 64,4,0xbf9f0000\n.section .note,"",@note\n.p2align 2\n.incbin "pal.note"\n'

    ident = hashlib.sha256(b'overclockers-' + gfx.encode() + name.encode() + entry.encode() + body).digest()[:16]
    meta = msgpack.unpackb(note, strict_map_key=False)
    p, = meta['amdpal.pipelines']
    if compose:
        p['.user_data_limit'] = 4 + 48 + len(sets)
    hw, compute = p['.hardware_stages']['.cs'], p['.compute_registers']
    assert hw['.user_data_reg_map'][2:7] == [52, 53, 54, 55, 0x10000002]
    threads = 128
    hw.update({'.wavefront_size': 32, '.vgpr_count': c['vgprs'], '.vgpr_count_max': c['vgprs'], '.sgpr_count': max(20, c['sgprs']),
               '.lds_size': c['lds'] * 512, '.float_mode': c['float_mode'], '.mem_ordered': bool(c['ordered']), '.wgp_mode': bool(c['wgp']),
               '.orig_threadgroup_dimensions': [threads, 1, 1], '.threadgroup_dimensions': [threads, 1, 1]})
    hw.pop('.checksum_value', None)
    compute['.tidig_comp_cnt'] = 0
    if family == 'Rdna3':
        hw['.user_sgprs'] = 16
        compute['.tg_size_en'] = True
    p['.shaders']['.compute']['.api_shader_hash'] = list(struct.unpack('<QQ', ident))
    p['.internal_pipeline_hash'] = list(struct.unpack('>QQ', ident))
    packed = msgpack.packb(meta, use_bin_type=True)
    (path / 'pal.note').write_bytes(struct.pack('<III', 7, len(packed), 32) + b'AMDGPU\0\0' + packed + bytes(-len(packed) % 4))
    (path / 'entry.s').write_text(entry)
    sp.run(['clang', '-target', 'amdgcn-amd-amdpal', '-mcpu=' + clang_name.get(gfx, gfx), '-c', 'entry.s', '-o', 'kernel.elf'], cwd=path, check=True)
    elf = (path / 'kernel.elf').read_bytes()
    assert elf[48] == machine and elf.count(body) == 1 and elf[18] == 224, (gfx, hex(elf[48]))
    assert b'no relocations' in sp.check_output(['llvm-readelf', '-r', 'kernel.elf'], cwd=path)
    return dict(elf=elf, body=body, config=c)


if __name__ == '__main__':
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        list(pool.map(spirv, [(family, name) for name, k in kernels.items() for family in k[4]]))
        jobs = [(family, name, chip) for name, k in kernels.items() for family in k[4] for chip in families[family]]
        objects = dict(zip([(n, c[1]) for f, n, c in jobs], pool.map(build, jobs)))

    out = ['// Generated by experiments/aco-win-rdna2/overclockers_objects.py from the kernels in src/aco/overclockers, which are Overclockers\'',
           '// (https://github.com/Overclockers/XeFG-Native-ACO, GPLv3, derived from FakeMichau\'s dlssg-to-xefg)', '#pragma once', '#include "Matrix.h"',
           'namespace Overclockers {', 'enum class Kernel : unsigned char { ' + ', '.join(kernels) + ', Count };']
    rows, total = [], 0
    for name, (number, source, defines, sets, wanted) in kernels.items():
        for family in wanted:
            # Chips whose code is the same share an object. Their ELF differs in the machine, the hashes and the registers in the metadata,
            # so an object is kept for each where the code differs only
            groups = []
            for chip, gfx, machine in families[family]:
                o = objects[name, gfx]
                same = next((g for g in groups if g[0][1]['body'] == o['body'] and g[0][1]['config'] == o['config']), None)
                same.append((machine, o)) if same else groups.append([(machine, o)])
            for n, group in enumerate(groups):
                elf, label = group[0][1]['elf'], f'{family}{name}{n or ""}'
                total += len(elf)
                out.append(f'alignas(8) inline constexpr unsigned char {label}[] = {{')
                out += [','.join(map(str, elf[i:i + 32])) + ',' for i in range(0, len(elf), 32)] + ['};']
                rows += [f'    {{ Kernel::{name}, {machine}, {number}, {label}, sizeof({label}) }},' for machine, _ in group]
            c = group[0][1]['config']
            print(f'{family} {name:14} {number} {len(elf):6} bytes {c["vgprs"]:4} VGPRs {c["lds"] * 512:6} LDS {len(groups)} copies')
    out += ['// machine: in the ELF header, set to the GPU\'s when it\'s loaded. number: the resource\'s in XeFG-Native-ACO',
            'struct Object { Kernel kernel; unsigned char machine; unsigned short number; const unsigned char* data; unsigned bytes; };',
            'inline constexpr Object Objects[] = {', *rows, '};', '}']
    (repo / 'src/aco/OverclockersObjects.h').write_text('\n'.join(out) + '\n')
    print(len(objects), 'PAL objects,', total, 'bytes')
