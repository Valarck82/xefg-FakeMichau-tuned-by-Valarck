"""A kernel's DXIL container with another root signature: its constant buffers' tables say that the data in them doesn't change from when a
table is set until the list has run (DATA_STATIC), instead of only while the list runs. The shader's code stays byte for byte.
build_optical_dxil.py uses it. Alone it adds those kernels to the TunedOpticalDxil.h that there is: python3 static_tables.py"""
import re
import struct
from math import floor, sin
from pathlib import Path

STATIC = 8  # D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC
KERNELS = ("WarpMap", "WarpMapHdr")


def digest(container):
    """What dxc signs a container with: MD5's rounds, with its own padding, of all that follows the digest"""
    data = container[20:]
    bits = len(data) * 8
    whole, rest = data[:len(data) // 64 * 64], data[len(data) // 64 * 64:]
    first, last = struct.pack("<I", bits), struct.pack("<I", bits >> 2 | 1)
    if len(rest) >= 56:
        whole += (rest + b"\x80").ljust(64, b"\0") + first + bytes(56) + last
    else:
        whole += first + (rest + b"\x80").ljust(56, b"\0") + last
    shifts = [7, 12, 17, 22] * 4 + [5, 9, 14, 20] * 4 + [4, 11, 16, 23] * 4 + [6, 10, 15, 21] * 4
    adds = [floor(abs(sin(i + 1)) * 2**32) for i in range(64)]
    state = [0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476]
    for at in range(0, len(whole), 64):
        words = struct.unpack_from("<16I", whole, at)
        a, b, c, d = state
        for i in range(64):
            f, g = ((b & c | ~b & d, i), (d & b | ~d & c, 5 * i + 1), (b ^ c ^ d, 3 * i + 5), (c ^ (b | ~d & 0xFFFFFFFF), 7 * i))[i // 16]
            f = (f + a + adds[i] + words[g % 16]) & 0xFFFFFFFF
            a, d, c, b = d, c, b, (b + (f << shifts[i] | f >> 32 - shifts[i])) & 0xFFFFFFFF
        state = [(x + y) & 0xFFFFFFFF for x, y in zip(state, (a, b, c, d))]
    return struct.pack("<4I", *state)


def static_tables(blob):
    assert blob[:4] == b"DXBC" and struct.unpack_from("<I", blob, 24)[0] == len(blob) and digest(blob) == blob[4:20]
    out, changed = bytearray(blob), 0
    for part in struct.unpack_from(f"<{struct.unpack_from('<I', blob, 28)[0]}I", blob, 32):
        if blob[part:part + 4] != b"RTS0":
            continue
        at = part + 8
        version, parameters, first = struct.unpack_from("<3I", blob, at)
        assert version == 2 # 1.1, whose ranges have flags
        for i in range(parameters):
            kind, _, table = struct.unpack_from("<3I", blob, at + first + 12 * i)
            if kind: # not a table
                continue
            count, ranges = struct.unpack_from("<2I", blob, at + table)
            for r in range(at + ranges, at + ranges + 24 * count, 24):
                if struct.unpack_from("<I", blob, r)[0] == 2: # CBV
                    assert not struct.unpack_from("<I", blob, r + 16)[0]
                    struct.pack_into("<I", out, r + 16, STATIC)
                    changed += 1
    assert changed
    out[4:20] = digest(out)
    return bytes(out)


def lines(name, blob):
    """In the header, after the kernel's own: the same bindings and constants"""
    code = static_tables(blob)
    return [f"inline constexpr uint8_t Native{name}StaticDxil[] = {{"] + ["\t" + ",".join(map(str, code[i:i + 32])) + "," for i in range(0, len(code), 32)] + [
        "};", f"inline constexpr NativeKernel Native{name}Static{{ {{ Native{name}StaticDxil, sizeof(Native{name}StaticDxil) }}, Native{name}.xefg, "
        f"Native{name}.xefgCount, Native{name}.own, Native{name}.ownCount, Native{name}.words, {{}} }};", ""]


if __name__ == "__main__":
    header = Path(__file__).resolve().parent / "TunedOpticalDxil.h"
    text = header.read_text()
    for name in KERNELS:
        assert f"Native{name}Static" not in text
        blob = bytes(map(int, re.search(rf"Native{name}Dxil\[\] = \{{([^}}]*)\}}", text)[1].replace("\n", "").strip().strip(",").split(",")))
        end = text.index("\n\n", text.index(f"NativeKernel Native{name}{{")) + 2
        text = text[:end] + "\n".join(lines(name, blob)) + "\n" + text[end:]
        text = text.replace(f"&Native{name},", f"&Native{name}, &Native{name}Static,").replace(f'"{name}",', f'"{name}", "{name}Static",')
    header.write_text(text, encoding="ascii", newline="\n")
