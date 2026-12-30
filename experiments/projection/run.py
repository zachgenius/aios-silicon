"""Locate two Q8_0 tensors in a trusted local GGUF v3, then run the native probe."""
import argparse, hashlib, struct, subprocess
from pathlib import Path

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("model", type=Path)
parser.add_argument("--token", type=int, default=42)
args = parser.parse_args()
model = args.model.expanduser().resolve()
token = args.token
projection = "blk.0.attn_qkv_gate.weight"
embedding = "token_embd.weight"
rowbytes = 2048 // 32 * 34

with model.open("rb") as f:
    def num(fmt):
        return struct.unpack("<"+fmt, f.read(struct.calcsize("<"+fmt)))[0]
    def string():
        return f.read(num("Q")).decode()
    def skip(t):
        if t == 8:
            f.seek(num("Q"), 1)
        elif t == 9:
            kind, count = num("I"), num("Q")
            for _ in range(count):
                skip(kind)
        else:
            f.seek(struct.calcsize("<"+"BbHhIif?xxQqd"[t]), 1)
    if f.read(4) != b"GGUF" or num("I") != 3:
        raise ValueError("expected a GGUF v3 model")
    tensors, fields = num("Q"), num("Q")
    align = 32
    for _ in range(fields):
        key, kind = string(), num("I")
        if key == "general.alignment" and kind == 4:
            align = num("I")
        else:
            skip(kind)
    entries = {}
    for _ in range(tensors):
        key = string()
        shape = [num("Q") for _ in range(num("I"))]
        kind, offset = num("I"), num("Q")
        if key in (embedding, projection):
            if kind != 8 or len(shape) != 2 or shape[0] != 2048:
                raise ValueError(f"expected Q8_0 with width 2048 for {key}")
            entries[key] = (shape[1], offset)
    base = (f.tell()+align-1)//align*align
    vocab, e = entries[embedding]
    rows, w = entries[projection]
    if rows != 12288 or not 0 <= token < vocab:
        raise ValueError("wrong row count or invalid token")
    for key, pos, size in [(embedding, base+e+token*rowbytes, rowbytes),
                           (projection, base+w, rows*rowbytes)]:
        f.seek(pos)
        data = f.read(size)
        if len(data) != size:
            raise ValueError(f"truncated tensor {key}")
        print(f"{key} bytes={size} sha256={hashlib.sha256(data).hexdigest()}")
print(f"{model.name} | raw embedding token {token}", flush=True)
exe = here.parents[1] / "build" / "project"
subprocess.run([exe, model, str(base+e+token*rowbytes), str(base+w), here/"project.metal"],check=True)
