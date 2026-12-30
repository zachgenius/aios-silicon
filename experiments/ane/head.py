"""Extract one real query head and two test inputs without importing an ML library."""
from hashlib import file_digest, sha256
import json
import math
from pathlib import Path
import struct
import sys

if sys.argv[1:] not in ([],["--full"]):
    raise SystemExit("usage: head.py [--full]")
full=len(sys.argv)>1
height=2048 if full else 128
first=64 if full else 0


def read(f,name,shape,rows,offset=0):
    entry=header[name+".weight"]
    start,stop=entry["data_offsets"]
    if entry["dtype"]!="BF16" or entry["shape"]!=shape or stop-start!=2*math.prod(shape):
        raise ValueError(name)
    f.seek(data+start+offset*2048)
    return [struct.unpack("<1024f",b"".join(b"\0\0"+word for word, in
            struct.iter_unpack("<2s",f.read(2048)))) for _ in range(rows)]


with open("models/qwen3/model.safetensors","rb") as f:
    sha=file_digest(f,"sha256").hexdigest()
    if sha!="f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b":
        raise ValueError("unexpected Qwen checkpoint")
    f.seek(0)
    size,=struct.unpack("<Q",f.read(8))
    header=json.loads(f.read(size))
    data=8+size
    weights=read(f,"model.layers.0.self_attn.q_proj",[2048,1024],height)
    gain,=read(f,"model.layers.0.input_layernorm",[1024],1)
    embeds=read(f,"model.embed_tokens",[151936,1024],64,first)

dense=[]
for row in embeds:
    scale=1/math.sqrt(math.fsum(x*x for x in row)/1024+1e-6)
    dense.append([x*scale*g for x,g in zip(row,gain)])
inputs=[x for col in zip(*dense) for x in col]
reference=[math.fsum(map(float.__mul__,w,x)) for w in weights for x in dense]
payload=(b"".join(struct.pack("<1024e",*w) for w in weights)+
         struct.pack("<65536e",*inputs)+struct.pack(f"<{height*64}d",*reference))
dest=Path("build/ane/query.bin" if full else "build/ane/head.bin")
dest.parent.mkdir(exist_ok=True,parents=True)
dest.write_bytes(payload)
print("E51 model",sha,f"layer=0 input=1024 rows={height} ids={first}..{first+63}")
print("fixture",sha256(payload).hexdigest(),len(payload))
