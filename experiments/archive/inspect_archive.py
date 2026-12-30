"""Read only the specific two-level format produced by this M3 Max projection experiment."""
from pathlib import Path
import hashlib, struct

def section(obj, seg, sec):
    magic, cpu, sub, _, count = struct.unpack_from('<5I', obj)
    if (magic, cpu, sub) != (0xfeedfacf, 0x01000013, 0x1a3):
        raise ValueError('Expected a G15S Mach-O for this test')
    pos = 32
    for _ in range(count):
        cmd, size = struct.unpack_from('<II', obj, pos)
        if cmd == 0x19:
            nsects, = struct.unpack_from('<I', obj, pos+64)
            for i in range(nsects):
                name, segment, _, length, start = struct.unpack_from('<16s16sQQI',obj,pos+72+i*80)
                if (segment.rstrip(b'\0'),name.rstrip(b'\0')) == (seg, sec):
                    if start+length > len(obj):
                        raise ValueError('truncated section')
                    print(f'{seg.decode()},{sec.decode()}: {length} bytes, relative offset {start}')
                    return obj[start:start+length]
        pos += size
    raise ValueError(f'Missing section {sec}')

archive = Path('projection.archive').read_bytes()
magic, count = struct.unpack_from('>II',archive)
if magic != 0xcbfebabe:
    raise ValueError('Not the expected Metal archive format')
for i in range(count):
    cpu, sub, start, size, _ = struct.unpack_from('>5I', archive, 8+20*i)
    if (cpu, sub) == (0x1000013, 0x1a3):
        gpu = archive[start:start+size]
        print(f'applegpu_g15s: {len(gpu)} bytes')
        obj = section(gpu,b'__TEXT',b'__compute')
        code = section(obj,b'__TEXT',b'__text')
        print('Text sha256:',hashlib.sha256(code).hexdigest())
        Path('gpu.macho').write_bytes(gpu)
        Path('compute.o').write_bytes(obj)
        Path('project.g15s.bin').write_bytes(code)
        break
else:
    raise ValueError('No G15S slice')
