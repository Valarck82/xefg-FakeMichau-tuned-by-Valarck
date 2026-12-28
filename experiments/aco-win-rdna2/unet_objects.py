"""Generate the native DX12 objects of the fusion U-Net (src/aco/UNetObjects.h). No GPU, nothing is dispatched.

usage: unet_objects.py <mesa patched with patch_mesa.py and built> [work directory]
Every kernel is the SPIR-V that the port runs on Vulkan, by the same name, compiled by ACO for the seven RDNA 2 targets.
The metadata is the one of DirectBlob.h's object with the kernel's registers, LDS and threads."""
import hashlib, json, os, re, struct, subprocess as sp, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import msgpack

here = Path(__file__).resolve().parent
repo = here.parents[1]
mesa = Path(sys.argv[1]).resolve()
lab = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else repo / 'obj/aco/unet'
lab.mkdir(parents=True, exist_ok=True)
targets = [('navi21', 0x36), ('navi22', 0x37), ('navi23', 0x38), ('vangogh', 0x39), ('navi24', 0x3e), ('rembrandt', 0x3d),
           ('raphael_mendocino', 0x45)]

# Kernel: the layer's output channels, OC, WAVES, OSPLIT as in the variant tables of the SPIR-V headers (waves of 32)
kernels = {
    'PortUNetDot32_1': (32, 16, 4, 2), 'PortUNetDot32_12': (32, 8, 2, 1), 'PortUNetDot32_22': (32, 16, 4, 1),
    'PortUNetDot32_2': (64, 16, 2, 1), 'PortUNetDot32_13': (64, 16, 4, 2),
    'AcoDeep3_o8w4P': (128, 8, 4, 1), 'AcoDeep3_o8w4O2P': (128, 8, 4, 2),
    'AcoDeep4_o8p2w4B2P': (64, 8, 4, 1), 'AcoDeep4_o8w4O2P': (64, 8, 4, 2),
    'AcoDeep5_o16w4O2P': (64, 16, 4, 2), 'AcoDeep5_o16w1P': (64, 16, 1, 1),
    'AcoDeep6_o16w2B2P': (32, 16, 2, 1), 'AcoDeep6_o16w4O2P': (32, 16, 4, 2), 'AcoDeep6_o8p2w4P': (32, 8, 4, 1),
    'TunedUNetLayer7': (32, 16, 4, 1),
    'AcoDeep8_o16w2P': (16, 16, 2, 1), 'AcoDeep8_o16p4w4P': (16, 16, 4, 1), 'AcoDeep8_o16p2w4P': (16, 16, 4, 1),
    'TunedUNetLayer9': (16, 16, 4, 1),
    'PortUNetDot32_10': (16, 16, 4, 1), 'PortUNetDot32_19': (16, 16, 2, 1), 'PortUNetDot32_30': (16, 16, 2, 1),
    'TunedUNetScale0': (16, 16, 4, 1), 'TunedUNetScale3': (16, 16, 2, 1),
    'TunedUNetScale1': (16, 16, 4, 1), 'TunedUNetScale4': (16, 16, 4, 1),
}
spirv, variants = {}, {}
for name in ['PortDot.h', 'tuned/TunedNetworks.h', 'tuned/TunedUNetScale.h', 'tuned/AcoUNet.h']:
    text = (repo / 'src/shaders' / name).read_text()
    for kernel, data in re.findall(r'\buint8_t (\w+)\[\] = \{([^}]*)\}', text):
        if kernel in kernels:
            spirv[kernel] = bytes(int(x, 0) for x in re.findall(r'\w+', data))
    for kernel, oc, px, lanes, waves, osplit in re.findall(
            r'\{ (\w+), sizeof\(\w+\), (\d+), (\d+), (\d+), (\d+), (\d+), \d+, \d+, \w+, \w+ \}', text):
        if kernel in kernels:
            variants[kernel] = tuple(map(int, (lanes, oc, waves, osplit)))
for kernel, (channels, *variant) in kernels.items():
    assert variants[kernel] == (32, *variant), kernel

# As the flow objects' prologue (direct_targets.py), with the spatial groups and the magic in words 12 .. 15 of the
# table: the U-Net's up layers read words 10 and 11.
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
    s_load_dwordx4 s[24:27], s[8:9], 0x30
    s_waitcnt lgkmcnt(0)
    s_cmp_eq_u32 s25, 0x58544632
    s_cbranch_scc0 .Lstop
    s_cmp_eq_u32 s26, 0xBA75C819
    s_cbranch_scc0 .Lstop
    s_cmp_eq_u32 s27, 0x079EFACE
    s_cbranch_scc0 .Lstop
    s_cmp_lt_u32 s16, s24
    s_cbranch_scc0 .Lstop
    s_cmp_lt_u32 s17, BLOCKS
    s_cbranch_scc0 .Lstop
    s_mov_b32 s6, s16
    s_mov_b32 s7, s17
    s_mov_b32 s8, s19
    s_nop 2
    .incbin "body.bin"
.Lstop:
    s_endpgm
.size _amdgpu_cs_main, .-_amdgpu_cs_main
.fill 64,4,0xbf9f0000
.section .note,"",@note
.p2align 2
.incbin "pal.note"
"""
lo, hi = bytes.fromhex('dec0a751'), bytes.fromhex('efbead4d')

# The metadata of the object that is known to import (DirectBlob.h)
reference = bytes(map(int, re.findall(r'\d+', (repo / 'src/aco/DirectBlob.h').read_text().split('upload[]={')[1].split('}')[0])))
name = b'\x07\0\0\0'
at = next(i for i in range(0, len(reference) - 20, 4)
          if reference[i:i + 4] == name and reference[i + 8:i + 19] == b'\x20\0\0\0AMDGPU\0')
note = reference[at + 20:at + 20 + struct.unpack_from('<I', reference, at + 4)[0]]

icd = lab / 'icd.json'
icd.write_text(json.dumps({'file_format_version': '1.0.1', 'ICD': {
    'api_version': '1.4.318', 'library_path': str(mesa / 'build/src/amd/vulkan/libvulkan_radeon.so')}}))
sp.run(['g++', '-O1', '-std=c++20', here / 'compile_null.cpp', '-o', lab / 'compile', '-lvulkan'], check=True)


def build(job):
    kernel, index = job
    channels, oc, waves, osplit = kernels[kernel]
    threads, blocks = 32 * waves, channels // (oc * osplit)
    chip, machine = targets[index]
    gfx = f'gfx103{index}'
    path = lab / gfx / kernel
    path.mkdir(parents=True, exist_ok=True)
    (path / 'kernel.spv').write_bytes(spirv[kernel])
    sp.run(['spirv-val', '--target-env', 'vulkan1.3', 'kernel.spv'], cwd=path, check=True)
    env = dict(os.environ, RADV_FORCE_FAMILY=chip, VK_DRIVER_FILES=str(icd), MESA_SHADER_CACHE_DISABLE='true',
               VK_LOADER_LAYERS_DISABLE='~implicit~')
    device = sp.run([lab / 'compile', 'kernel.spv'], cwd=path, env=env, check=True, stdout=sp.PIPE, stderr=sp.DEVNULL).stdout
    assert chip.upper().encode() in device, device
    c = json.loads((path / 'config.json').read_text())
    body = (path / 'body.bin').read_bytes()
    assert (c['wave'], c['user_sgprs'], c['input_sgprs']) == (32, 6, 9)
    assert not c['scratch'] and not c['spills'] and len(body) == c['code_bytes'] and c['sgprs'] <= 128 and c['vgprs'] <= 256

    text = entry.replace('BLOCKS', str(blocks))
    ident = hashlib.sha256(b'unet-' + gfx.encode() + kernel.encode() + text.encode() + body).digest()[:16]
    meta = msgpack.unpackb(note, strict_map_key=False)
    p = meta['amdpal.pipelines'][0]
    # RADV gives the LDS in units of 512 bytes. 108 scalar registers, all that a wave has, as DirectBlob.h's object
    p['.hardware_stages']['.cs'].update({
        '.sgpr_count': 108, '.vgpr_count': c['vgprs'], '.vgpr_count_max': c['vgprs'], '.lds_size': c['lds'] * 512,
        '.wgp_mode': bool(c['wgp']), '.threadgroup_dimensions': [threads, 1, 1],
        '.orig_threadgroup_dimensions': [threads, 1, 1], '.float_mode': c['float_mode'],
        '.ieee_mode': bool(c['rsrc1'] & (1 << 23)), '.mem_ordered': bool(c['ordered'])})
    p['.internal_pipeline_hash'] = struct.unpack('>QQ', ident)
    p['.shaders']['.compute']['.api_shader_hash'] = struct.unpack('<QQ', ident)
    packed = msgpack.packb(meta)
    (path / 'pal.note').write_bytes(struct.pack('<III', 7, len(packed), 32) + b'AMDGPU\0\0' + packed + bytes(-len(packed) % 4))
    (path / 'entry.s').write_text(text)
    sp.run(['clang', '-target', 'amdgcn-amd-amdpal', '-mcpu=' + gfx, '-c', 'entry.s', '-o', 'kernel.elf'], cwd=path, check=True)
    elf = (path / 'kernel.elf').read_bytes()
    assert elf[48] == machine and elf.count(body) == 1 and elf[:8] == reference[:8] and elf[18] == 224
    assert b'no relocations' in sp.check_output(['llvm-readelf', '-r', 'kernel.elf'], cwd=path)
    assert elf.index(lo) == 260 and elf.index(hi) == 268
    for marker in (lo, hi, ident[:8]):
        assert elf.count(marker) == 1
    key = b'.api_shader_hash'
    assert elf.count(key) == 1
    api, internal = elf.index(key) + len(key) + 2, elf.index(ident[:8])
    assert elf[api - 2:api] == b'\x92\xcf' and elf[internal - 2:internal] == b'\x92\xcf'
    # The guard as it was assembled
    code = sp.check_output(['llvm-objdump', '-d', '--mcpu=' + gfx, 'kernel.elf'], cwd=path)
    assert int(re.search(rb's_cmp_lt_u32 s17, (\d+)', code)[1]) == blocks
    return dict(elf=elf, body=body, api=api, hash=internal, machine=machine, threads=threads, blocks=blocks, config=c)


jobs = [(kernel, index) for kernel in kernels for index in range(len(targets))]
with ThreadPoolExecutor(os.cpu_count()) as pool:
    objects = dict(zip(jobs, pool.map(build, jobs)))


def numbers(b):
    return ','.join(map(str, b))


# One copy of each kernel's object: between targets only the machine and the two hashes differ
out = ['// Generated by experiments/aco-win-rdna2/unet_objects.py.', '#pragma once', '#include "FlowObjects.h"', 'namespace Aco22 {']
images = []
for kernel in kernels:
    first = objects[kernel, 1]
    for index in range(len(targets)):
        o = objects[kernel, index]
        assert o['body'] == first['body'] and o['config'] == first['config'], (kernel, index)
        clone = bytearray(first['elf'])
        clone[48] = o['machine']
        for at in (first['api'], first['hash']):
            clone[at:at + 17] = o['elf'][at:at + 17]
        assert clone == o['elf'], (kernel, index)
    elf = first['elf']
    out.append(f'inline constexpr unsigned char UNet{kernel}[] = {{')
    out += [numbers(elf[n:n + 32]) + ',' for n in range(0, len(elf), 32)] + ['};']
    images.append(f'    {{ {kernel}, {first["threads"]}, {first["blocks"]}, {{ UNet{kernel}, sizeof(UNet{kernel}), {first["api"]}, {first["hash"]}, {{')
    for index in range(len(targets)):
        o = objects[kernel, index]
        a, h = first['api'], first['hash']
        images.append(f'        {{ {o["machine"]}, {{{numbers(o["elf"][a:a + 17])}}}, {{{numbers(o["elf"][h:h + 17])}}} }},')
    images.append('    } } },')
    c = first['config']
    print(f'{kernel:20} {first["threads"]:4} threads {first["blocks"]:2} blocks {len(elf):6} bytes {c["vgprs"]:4} VGPRs {c["lds"] * 512:6} LDS')
out += ['// spirv: the same kernel for Vulkan, which says what it computes and its groups (PortUNetDotVariant)',
        'struct UNetObject { const unsigned char* spirv; unsigned threads, blocks; FlowImage image; };',
        'inline constexpr UNetObject UNetObjects[] = {', *images, '};', '}']
(repo / 'src/aco/UNetObjects.h').write_text('\n'.join(out) + '\n')
print(len(objects), 'PAL objects,', sum(len(objects[k, 1]['elf']) for k in kernels), 'bytes')
