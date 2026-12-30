"""Independent scalar reference for E29 bytes, original tensors and layout."""
import hashlib
import json
import math
import mmap
from pathlib import Path
import struct

from block_quant import Packer
from compile import HASHES, SOURCE, require, schema, unique


def f32(x):
    return struct.unpack("<f",struct.pack("<f",x))[0]


def scalar(raw,bits):
    vals = [struct.unpack("<f",b"\0\0"+raw[i:i+2])[0] for i in range(0,64,2)]
    limit = (1<<(bits-1))-1
    scale = f32(max(map(abs,vals))/limit)
    word = 0
    for i,v in enumerate(vals):
        q = min(limit,math.floor(f32(abs(v)/scale)+0.5)) if scale else 0
        word |= ((-q if v<0 else q) % (1<<bits)) << (i*bits)
    return struct.pack("<f",scale)+word.to_bytes(bits*4,"little")


def edges(bits):
    pack = Packer(bits)
    limit = (1<<(bits-1))-1
    values = [0,-0.0,limit,-limit,0.5,-0.5,1.5,-1.5]*4
    block = b"".join(struct.pack("<f",x)[2:] for x in values)
    zero = bytes(64)
    expected = scalar(block,bits)
    require(pack.encode(zero+block+zero)==bytes(pack.block_bytes)+expected+bytes(pack.block_bytes),
            "rounding, order or zero mismatch")
    if bits==4:
        require(expected[4:8]==bytes.fromhex("0097f1e2"),"Q4 signed nibbles")
    for bad in (b"",block[:-1],block+b"\0",b"\x80\x7f"+block[2:],b"\xc1\x7f"+block[2:]):
        try:
            pack.encode(bad)
        except ValueError:
            continue
        raise AssertionError("invalid input accepted")


def check_image(source,header,base,bits):
    root = Path(f"build/qwen-q{bits}")
    m = json.loads((root/"manifest.json").read_text(),object_pairs_hook=unique)
    require(m["format"]=="aios-group-v1" and m["bits"]==bits and m["group"]==32 and
            m["scale"]=="F32LE" and m["source"]==HASHES["model.safetensors"],"format mismatch")
    require(m["alias"]=={"lm_head.weight":"model.embed_tokens.weight"} and
            set(m["tensors"])==set(schema())-{"lm_head.weight"},"tensor set")
    pos = samples = matrices = norms = 0
    with (root/f"weights.q{bits}").open("rb") as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as data:
        require(hashlib.sha256(data).hexdigest()==m["sha256"],"image digest")
        for key,item in m["tensors"].items():
            dims = header[key]["shape"]
            a,b = header[key]["data_offsets"]
            require(dims==item["shape"] and pos==item["offset"] and pos%256==0,"layout")
            if len(dims)==1:
                require(item["bits"]==16 and data[pos:pos+b-a]==source[base+a:base+b],"norm mismatch")
                length = b-a
                norms += 1
            else:
                rows,cols = dims
                require(item["bits"]==bits and cols%32==0,"matrix format")
                stride = 4+4*bits
                length = rows*cols//32*stride
                # First/last and middle groups in three different rows.
                for row in (0,rows//2,rows-1):
                    for col in (0,cols//64,cols//32-1):
                        group = row*(cols//32)+col
                        i,j = base+a+64*group,pos+stride*group
                        require(data[j:j+stride]==scalar(source[i:i+64],bits),f"packed sample {key}")
                        samples += 1
                matrices += 1
            require(item["bytes"]==length,"tensor length")
            pos += length
        require(pos==len(data)==m["layout"]["bytes"]=={4:372621312,8:670613504}[bits],"file size")
    print(f"E29 layout bits={bits} matrices={matrices} norms={norms} groups_checked={samples} "
          f"edges=pass bytes={pos} sha256={m['sha256']}")


if __name__=="__main__":
    with (SOURCE/"model.safetensors").open("rb") as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as src:
        base = 8+struct.unpack_from("<Q",src)[0]
        header = json.loads(src[8:base],object_pairs_hook=unique)
        for b in (8,4):
            edges(b)
            check_image(src,header,base,b)
