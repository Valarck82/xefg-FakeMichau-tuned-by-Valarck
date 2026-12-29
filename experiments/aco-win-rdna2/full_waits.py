"""The five flow kernels' objects without what they take for granted of the driver. Run once after flow_objects.py: python3 full_waits.py

Newer Mesa (aco_insert_waitcnt.cpp) lets a kernel in CU mode go past s_barrier once its shared memory writes have been issued,
s_waitcnt_depctr vm_vsrc(0), since one CU handles them in order. That's no longer so if the driver runs the kernel in WGP mode.
s_waitcnt lgkmcnt(0), as in the U-Net's objects, is right in both. And RADV sets MEM_ORDERED for every compute shader, but the
dump that these were made from has it at 0. Neither is known to have broken anything. Both changes keep every size and address."""
import hashlib
import re
from pathlib import Path

aco = Path(__file__).resolve().parents[2] / 'src/aco'
ISSUED, DONE, BARRIER = (w.to_bytes(4, 'little') for w in (0xBFA3FFE3, 0xBF8CC07F, 0xBF8A0000))
ORDERED, API = b'.mem_ordered', b'.api_shader_hash'


def parse(text):
    return bytearray(map(int, text.replace('\n', '').strip(', ').split(',')))


def numbers(b):
    return ','.join(map(str, b))


def rows(b):
    return '\n' + ''.join(numbers(b[n:n + 32]) + ',\n' for n in range(0, len(b), 32))


def change(elf):
    assert elf[:4] == b'\x7fELF' and elf.count(ORDERED + b'\xc2') == 1
    assert elf.count(ISSUED + BARRIER) == elf.count(BARRIER) <= 1
    at = elf.find(ISSUED + BARRIER)
    if at >= 0:
        assert at % 4 == 0
        elf[at:at + 4] = DONE
    elf[elf.index(ORDERED) + len(ORDERED)] = 0xC3


# Other objects to the driver's caches. Internal: 16 bytes as two big endian words of the note. The API's: each word the other way round
def hashes(internal):
    assert len(internal) == 17 and internal[8] == 0xCF
    ident = hashlib.sha256(b'full waits' + bytes(internal[:8]) + bytes(internal[9:])).digest()[:16]
    return ident[7::-1] + b'\xcf' + ident[:7:-1], ident[:8] + b'\xcf' + ident[8:]


HASH = int(re.search(r'constexpr unsigned Hash=(\d+);', (aco / 'DirectBlob.h').read_text())[1])


def whole(match):
    elf = parse(match[2])
    change(elf)
    api = elf.index(API) + len(API) + 2
    old = hashes(elf[HASH:HASH + 17])
    assert elf[api - 2:api] == elf[HASH - 2:HASH] == b'\x92\xcf'
    elf[api:api + 17], elf[HASH:HASH + 17] = old
    return match[1] + rows(elf) + '}'


for name, count in (('DirectBlob.h', 1), ('DirectTargets.h', 6)):
    text, n = re.subn(r'(char (?:upload|gfx103\d)\[\]\s*=\s*\{)([^}]+)\}', whole, (aco / name).read_text())
    assert n == count
    (aco / name).write_text(text)

text = (aco / 'FlowObjects.h').read_text()
TARGET = r'\{ (\d+), \{([\d,]+)\}, \{([\d,]+)\} \}'


def target(m):
    api, internal = hashes(parse(m[3]))
    return f'{{ {m[1]}, {{{numbers(api)}}}, {{{numbers(internal)}}} }}'


text, n = re.subn(TARGET, target, text)
assert n == 28
images = re.findall(r'\{ (Flow\w+), sizeof\(Flow\w+\), (\d+), (\d+), \{\n(.*?)\n    \} \}', text, re.S)
assert len(images) == 4
for name, api, internal, targets in images:
    m = re.search(r'char ' + name + r'\[\] = \{([^}]+)\}', text)
    elf = parse(m[1])
    change(elf)
    # The array is the object of the second target, as flow_objects.py leaves it
    machine, *values = re.findall(TARGET, targets)[1]
    assert elf[48] == int(machine)
    for at, value in zip((int(api), int(internal)), values):
        assert elf[at - 2:at] == b'\x92\xcf'
        elf[at:at + 17] = parse(value)
    text = text[:m.start(1)] + rows(elf) + text[m.end(1):]
(aco / 'FlowObjects.h').write_text(text)
print('35 objects changed')
