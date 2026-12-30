"""E29 compile-time bridge. Chunk the original BF16 data without a float model copy."""
import ctypes as c
import math
from pathlib import Path


class Packer:
    def __init__(self,bits):
        if bits not in (4,8):
            raise ValueError("expected Q4 or Q8")
        self.bits = bits
        self.block_bytes = 4 + 4*bits
        self.pack = c.CDLL(str(Path("build/qwen-pack.dylib").resolve())).pack_blocks
        self.pack.argtypes = [c.c_char_p,c.c_size_t,c.c_uint,c.c_void_p,c.c_size_t,c.POINTER(c.c_double)]
        self.pack.restype = c.c_int
        self.energy = self.error = 0.0
        self.blocks = 0

    def encode(self,source):
        if not source or len(source)%64:
            raise ValueError("incomplete BF16 group")
        n = len(source)//64
        out = c.create_string_buffer(n*self.block_bytes)
        stats = (c.c_double*2)()
        rc = self.pack(bytes(source),len(source),self.bits,out,len(out),stats)
        if rc:
            raise ValueError(f"invalid BF16 block or scale ({rc})")
        self.energy += stats[0]
        self.error += stats[1]
        self.blocks += n
        return out.raw

    def relative(self):
        return math.sqrt(self.error/self.energy) if self.energy else 0.0
