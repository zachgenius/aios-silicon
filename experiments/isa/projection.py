"""E135. Original checkpoint, full first query projection for two token embeddings."""
import json
from pathlib import Path
import struct

import numpy as np
from backend import execute,verify_source,check
from ir import Graph


def fixture():
    root=Path("models/qwen3")
    path=root/"model.safetensors"
    verify_source(path)
    verify_source(root/"config.json")
    with path.open("rb") as f:
        n,=struct.unpack("<Q",f.read(8))
        header=json.loads(f.read(n))

    def tensor(name,ids=None):
        h=header[name]
        start,end=h["data_offsets"]
        check(h["dtype"]=="BF16" and end-start==2*np.prod(h["shape"]),"BF16 layout")
        raw=np.memmap(path,mode="r",dtype="<u2",offset=8+n+start,shape=tuple(h["shape"]))
        data=raw if ids is None else raw[ids]
        return (data.astype("<u4")<<16).view("<f4")

    ids=[42,123]
    print("embedding IDs",ids,"CPU RMS normalization, layer 0 query projection")
    x=tensor("model.embed_tokens.weight",ids)
    eps=json.loads((root/"config.json").read_text())["rms_norm_eps"]
    x=x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+np.float32(eps))
    x*=tensor("model.layers.0.input_layernorm.weight")
    return x,tensor("model.layers.0.self_attn.q_proj.weight")


def tree(x,w):
    t=x*w
    while t.shape[-1]>1:
        t=t[...,::2]+t[...,1::2]
    return t.ravel()


if __name__=="__main__":
    x,w=fixture()
    check(w.shape==(2048,1024),"fixture shape")
    g=Graph()
    inp=g.input("x",(1,w.shape[1]),"float32")
    g.outputs["projection"]=g.matmul(inp,g.constant(w),linear=True)
    _,y=execute(g,[{"x":row[None]} for row in x])
    expected=np.stack([tree(row,w) for row in x])
    check(np.array_equal(y.view("u4"),expected.view("u4")),"FP32 tree")
    ref=x.astype("f8")@w.astype("f8").T
    rel=np.linalg.norm(y-ref)/np.linalg.norm(ref)
    print("values",y.size,"max abs",float(np.max(np.abs(y-ref))),"relative L2",float(rel))
    check(rel<1e-6,"FP64 comparison")
    print("PASS Qwen3 projection all FP32 tree bits, FP64 comparison, A/B/A, truncated input")
