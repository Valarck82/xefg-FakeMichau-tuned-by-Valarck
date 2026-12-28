"""Patch Mesa 25.2.8 so that RADV writes a compute kernel's code for unet_objects.py. usage: patch_mesa.py <mesa source>

The argument layout is the one of the flow objects: s3 is the high half of the table's address, s4 the descriptors' low
half, s5 the push constants'. RADV has the high half as a constant and may put push constants in registers.

  meson setup build -Dvulkan-drivers=amd -Dgallium-drivers= -Dllvm=disabled -Dplatforms= -Dglx=disabled -Degl=disabled \\
    -Dgbm=disabled -Dopengl=false -Dgles1=disabled -Dgles2=disabled -Dvideo-codecs= -Dbuildtype=release
  ninja -C build src/amd/vulkan/libvulkan_radeon.so
"""
import sys
from pathlib import Path

vulkan = Path(sys.argv[1]) / 'src/amd/vulkan'
assert (Path(sys.argv[1]) / 'VERSION').read_text().strip() == '25.2.8'


def replace(name, old, new):
    path = vulkan / name
    text = path.read_text()
    assert text.count(old) == 1, (name, text.count(old))
    path.write_text(text.replace(old, new))


replace('nir/radv_nir_apply_pipeline_layout.c', 'nir_imm_int(b, state->address32_hi));',
        'get_scalar_arg(b, 1, state->args->descriptor_sets[31]));')
replace('radv_shader_args.c', '   if (!info->inline_push_constant_mask)\n',
        '   if (info->stage == MESA_SHADER_COMPUTE || !info->inline_push_constant_mask)\n')
replace('radv_shader_args.c', '         uint32_t mask = info->desc_set_used_mask;\n', '''\
         if (info->stage == MESA_SHADER_COMPUTE) {
            ac_add_arg(&args->ac, AC_ARG_SGPR, 1, AC_ARG_INT, NULL);
            ac_add_arg(&args->ac, AC_ARG_SGPR, 1, AC_ARG_INT, &args->descriptor_sets[31]);
            args->num_user_sgprs += 2;
         }
         uint32_t mask = info->desc_set_used_mask;
''')

# dump.inc for this version: no symbols in the binary, and WGP mode and memory order only in RSRC1
dump = (Path(__file__).resolve().parent / 'dump.inc').read_text()
for old, new in [('bin->symbols_size', '0u'), ('c->wgp_mode,c->mem_ordered', '(c->rsrc1>>29)&1,(c->rsrc1>>30)&1')]:
    assert dump.count(old) == 1
    dump = dump.replace(old, new)
path = vulkan / 'radv_shader.c'
text = path.read_text()
at = text.index('   return binary;', text.index('if (!radv_postprocess_binary_config(device, binary, args)) {'))
path.write_text(text[:at] + dump + text[at:])
