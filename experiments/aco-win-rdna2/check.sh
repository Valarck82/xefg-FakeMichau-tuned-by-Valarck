#!/usr/bin/env bash
set -eu
test ! -e /dev/dri
g++ -std=c++20 compile.cpp -o ../../obj/aco/compile -lvulkan
cd ../../obj/aco
env LD_PRELOAD="$PWD/compiler-device.so" VK_DRIVER_FILES="$PWD/icd.json" AMDGPU_GPU_ID=navi22 MESA_SHADER_CACHE_DISABLE=true VK_LOADER_LAYERS_DISABLE='~implicit~' XEFG_EXPORT=1 NO_DISPATCH=1 RADV_DEBUG=shaders ./compile >result.txt 2>err
spirv-val --target-env vulkan1.3 refine.spv
cat result.txt config.json
python3 - <<'PY'
import json,pathlib
c=json.load(open('config.json'))
b=pathlib.Path('body.bin').read_bytes()
assert c['wave']==32 and len(b)==c['code_bytes']>=c['exec_bytes']>0
assert not (c['spills'] or c['scratch'] or c['symbols_bytes'])
assert b'\x00\x00\x81\xbf' in b[:c['exec_bytes']]
PY
