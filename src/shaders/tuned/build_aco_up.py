"""Regenerate the optional RDNA 2 upsample for the Vulkan network port."""
from pathlib import Path
import subprocess
import tempfile

here = Path(__file__).resolve().parent
with tempfile.TemporaryDirectory() as directory:
    shader = Path(directory) / "up.spv"
    subprocess.run(["glslangValidator", "-V", "--quiet", "--target-env", "vulkan1.3", "-g0",
                    here / "AcoUp.comp", "-o", shader], check=True)
    subprocess.run(["spirv-val", "--target-env", "vulkan1.3", shader], check=True)
    data = shader.read_bytes()

lines = ["// Generated from AcoUp.comp by build_aco_up.py.", "#pragma once", "#include <cstdint>", "",
         "alignas(4) inline constexpr uint8_t AcoUp[] = {"]
lines += ["\t" + ",".join(map(str, data[i:i + 48])) + "," for i in range(0, len(data), 48)]
(here / "AcoUp.h").write_text("\n".join([*lines, "};", ""]))
