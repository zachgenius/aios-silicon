"""Exercise compiler passes with independent, small tensor operations."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import subprocess
import numpy as np
import torch
from safetensors.torch import save_file
from emit import build
from ir import Graph,check
from optimize import fuse


def case(k,expose=False):
    g=Graph()
    x=g.input("x",(1,3,k),"float32")
    gain=g.constant(np.linspace(0.5,1.5,k,dtype=np.float32))
    eps=g.constant(np.array(1e-5,dtype=np.float32))
    sq=g.point("mul",x,x)
    avg=g.reduce("mean",sq,-1)
    scale=g.point("rsqrt",g.point("add",avg,eps))
    normalized=g.point("mul",gain,g.point("mul",x,scale))
    act=g.point("silu",normalized)
    y=g.point("mul",act,x)
    # The first transpose changes shape but not storage order. The second
    # transpose swaps two non-singleton axes and must remain in the program.
    v=g.permute(y,[1,0,2])
    trans=g.permute(v,[2,1,0])
    w=torch.linspace(-0.1,0.1,17*k).reshape(17,k).bfloat16()
    bias=g.constant(np.arange(17,dtype=np.float32))
    scores=g.matmul(v,g.constant(w.float().numpy()),bias,True)
    g.outputs.update(scores=scores,trans=trans)
    if expose:
        g.outputs.update(shared=sq.view((3,k)),activation=act)
    return g,w


def main():
    shared,_=case(128,True)
    check(not any(op in ("silu_mul","rms_scale") for op,*_ in fuse(shared).calls),"exposed output lost")
    for k in (128,129):
        with TemporaryDirectory(dir="build/capture") as folder:
            root=Path(folder)
            image=root/"image"
            graph,w=case(k)
            save_file({"matrix":w},root/"weights.safetensors")
            opt=fuse(graph)
            check([o for o,*_ in opt.calls]==["rms_scale","silu_mul","transpose","linear"],"call pattern")
            build(graph,image,root,opt="vector")
            meta=json.loads((image/"manifest.json").read_text())
            check(len(meta["simd_kernels"])==(2 if k==128 else 1),"vector or fallback")
            x=np.random.default_rng(k).normal(size=(1,3,k)).astype("float32")
            z=x/np.sqrt(np.mean(x*x,axis=-1,keepdims=True)+1e-5)*np.linspace(.5,1.5,k,dtype="float32")
            v=(z/(1+np.exp(-z))*x).transpose(1,0,2)
            expected=np.concatenate([(v@w.float().numpy().T+np.arange(17)).ravel(),v.transpose(2,1,0).ravel()])
            for mode in ("cpu","gpu"):
                raw=subprocess.check_output([image/"run",mode],input=x.tobytes())
                check(np.allclose(np.frombuffer(raw,"float32"),expected,atol=1e-5,rtol=1e-5),
                      f"{mode} width {k}")
    print("PASS exposed intermediates, real and identity transposes, biased projections, 128/129 columns on CPU and Metal")


if __name__=="__main__":
    main()
