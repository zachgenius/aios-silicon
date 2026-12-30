"""E271. Compile one floating point rank-two safetensors operand into a native linear operator."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np
from safetensors import safe_open

from causal_pack import compile_one,save
from dense_codegen import shader
from probes import digest,check

ISA=Path("experiments/isa")


def read_matrix(shard,name):
    # Validate the container with the safetensors reader. Read the bytes
    # directly so BF16 does not require a conversion through NumPy.
    with safe_open(shard,framework="numpy") as file:
        view=file.get_slice(name)
        dtype,shape=view.get_dtype(),view.get_shape()
        check(dtype in ("BF16","F32") and len(shape)==2 and 0<min(shape)<=max(shape)<=65536,
              "unsupported tensor")
        item=2 if dtype=="BF16" else 4
        check(np.prod([(x+31)//32*32 for x in shape])*item<=512<<20,"matrix budget")
        with shard.open("rb") as f:
            n,=struct.unpack("<Q",f.read(8))
            check(0<n<=100_000_000,"header")
            desc=json.loads(f.read(n))[name]
            lo,hi=desc["data_offsets"]
            check(desc["dtype"]==dtype and desc["shape"]==shape and
                  0<=lo<hi<=shard.stat().st_size-8-n and hi-lo==shape[0]*shape[1]*item,
                  "matrix extent")
            f.seek(8+n+lo)
            raw=f.read(hi-lo)
            check(len(raw)==hi-lo,"short weight")
    return dtype,np.frombuffer(raw,"<u2" if item==2 else "<f4").reshape(shape)


def compile_matrix(shard,name,root):
    dtype,w=read_matrix(shard,name)
    m,k=w.shape
    M,K=[(x+31)//32*32 for x in w.shape]
    padded=np.zeros((M,K),w.dtype)
    padded[:m,:k]=w
    sha=digest(padded.tobytes())
    values=",".join(str(b) for b in bytes.fromhex(sha))
    root.mkdir()
    padded.tofile(root/"weights.bin")
    (root/"dense.inc").write_text(
        f"constexpr unsigned M={M},K={K},cols={m},inner={k},item={w.itemsize};\n"
        f"constexpr unsigned char expected[]={{{values}}};\n")
    code=shader("AW",2,2,shape=(M,K),dtype=dtype)
    raw=compile_one(code)
    save(root,"dense",raw)
    exe=root/"dense"
    subprocess.run(["xcrun","clang++","-std=c++20","-fobjc-arc","-O2","-ffp-contract=off",
                    "-Wl,-dead_strip","-framework","Metal","-framework","Foundation",
                    "-iquote",root,ISA/"dense.mm","-o",exe],check=True,timeout=60)
    binary=exe.read_bytes()
    check(b"newLibraryWithSource:" not in binary and b"kernel void " not in binary,"runtime source")
    print("tensor",shard,name,dtype,w.shape,"padded",padded.shape,"bytes",w.nbytes,padded.nbytes)
    print("source",digest(w.tobytes()),"image",sha,"archive",digest(raw),"binary",digest(binary))
    return exe,w


def test():
    rng=np.random.default_rng(271)
    samples=[
        ("graphs/text/model.safetensors","bert.encoder.layer.0.intermediate.dense.weight",33),
        ("graphs/text/model.safetensors","bert.encoder.layer.0.output.dense.weight",31),
        ("graphs/image/model.safetensors","vit.encoder.layer.0.intermediate.dense.weight",197),
        ("graphs/image/model.safetensors","classifier.weight",1),
        ("qwen3-8b/model-00001-of-00005.safetensors","model.layers.0.self_attn.k_proj.weight",64),
        ("qwen3-8b/model-00001-of-00005.safetensors","model.layers.0.mlp.down_proj.weight",32)]
    for i,(file,key,n) in enumerate(samples):
        with tempfile.TemporaryDirectory(dir="build/isa") as d:
            root=Path(d)/"image"
            exe,w=compile_matrix(Path("models")/file,key,root)
            m,k=w.shape
            x=rng.standard_normal((n,k),dtype=np.float32)
            wire=struct.pack("<I",n)+x.tobytes()
            def run(data,reason=None):
                p=subprocess.run([exe],input=data,capture_output=True,timeout=40)
                if reason:
                    check(p.returncode==1 and reason in p.stderr and not p.stdout,"guard "+str(reason))
                    return
                check(p.returncode==0 and b"GPU Apple M3 Max" in p.stderr,p.stderr.decode())
                print(p.stderr.decode().strip())
                return np.frombuffer(p.stdout,"<f4").reshape(-1,m)
            y=run(wire)
            check(y.shape==(n,m),"output shape")
            # Independent FP64 reference for every output, bounded strips for the large BF16 operands.
            acc=np.empty_like(y,dtype=np.float64)
            for j in range(0,m,512):
                a=w[j:j+512]
                if a.dtype==np.uint16:a=(a.astype("<u4")<<16).view("<f4")
                acc[:,j:j+512]=x.astype(np.float64)@a.astype(np.float64).T
            rel=np.linalg.norm(y-acc)/np.linalg.norm(acc)
            print("values",y.size,"relative L2",float(rel),"max abs",float(np.max(np.abs(y-acc))))
            check(np.isfinite(y).all() and rel<1e-4,"CPU reference")
            if i==0:
                for count in (0,257):run(struct.pack("<I",count),b"row limit")
                run(wire[:-1],b"input length")
                run(wire+b"x",b"trailing input")
                maximum=run(struct.pack("<I",256)+bytes(256*k*4))
                check(maximum.shape==(256,m) and not maximum.any(),"maximum rows")
                path=root/"weights.bin"
                with path.open("r+b") as f:
                    b=f.read(1)[0]
                    f.seek(0)
                    f.write(bytes([b^1]))
                run(wire,b"weight digest")
                with path.open("r+b") as f:f.truncate(8)
                run(wire,b"weight extent")
                print("PASS 6 malformed requests and weight images rejected")
    print("PASS six native matrix operators across three checkpoints, no end-to-end model claim")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="op",required=True)
    compile_cmd=commands.add_parser("compile")
    compile_cmd.add_argument("shard",type=Path)
    compile_cmd.add_argument("tensor")
    compile_cmd.add_argument("new_directory",type=Path)
    commands.add_parser("dense_check")
    args=parser.parse_args()
    if args.op=="compile":
        compile_matrix(args.shard,args.tensor,args.new_directory)
    else:test()
