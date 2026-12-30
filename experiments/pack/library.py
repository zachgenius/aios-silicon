"""Extract the library from a local, self-generated binary archive on this SDK."""
from pathlib import Path
import struct
import sys

archive = Path(sys.argv[1]) if len(sys.argv)>1 else Path("build/pack/decode.archive")
blob = archive.read_bytes()
magic, n = struct.unpack_from(">II", blob)
if magic != 0xcbfebabe or n > (len(blob)-8)//20:
    raise ValueError("unsupported Metal archive")
slices = [struct.unpack_from(">5I",blob,8+i*20) for i in range(n)]
library = None
for arch, sub, offset, size, _ in slices:
    if offset + size > len(blob):
        raise ValueError("truncated slice")
    if arch == 0x1000017 and blob[offset:offset+4] == b"MTLB":
        library = blob[offset:offset+size]
if not any(arch == 0x1000013 for arch, *_ in slices):
    raise ValueError("no native GPU slice")
if library is None:
    raise ValueError("no Metal library slice")
archive.with_suffix(".metallib").write_bytes(library)
print(f"Metal library {len(library)} bytes")
