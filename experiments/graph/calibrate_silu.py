"""Reproduce the FP32 exponential fit using scalar probes only, then test native SiLU."""
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import torch
from emit import build
from ir import Graph,check
from source_order import apply,COEFFICIENTS


def fma(x,y,z):
    return (x.astype("d")*np.float32(y)+z).astype("f")


def estimate(r,c):
    p=c[-1]
    for a in reversed(c[:-1]):
        p=fma(r,p,a)
    return fma(r*r,p,r)+1


def calibrate():
    # Start with the least-squares approximation from E422. Fit residuals
    # in the four high-order coefficients and resolve nearby FP32 roundings.
    r=np.random.default_rng(425).uniform(-.34657,.34657,4_000_000).astype("f")
    target=torch.from_numpy(r).exp().numpy()
    c=np.array([.5,1/6,.04166650399565697,.008333303965628147,
                .0013929610140621662,.00019894863362424076],dtype="f")
    diff=target-estimate(r,c)
    x=r.astype("d")[:,None]**np.arange(4,8)
    c[2:]+=np.linalg.solve(x.T@x,x.T@diff.astype("d"))
    delta=np.array([0,0,0,0,5e-8,0],dtype="f")
    idx=estimate(r,c-delta)!=estimate(r,c+delta)
    print("samples",len(r),"initial mismatches",np.count_nonzero(diff),"sensitive",int(idx.sum()))
    grid,labels=r[idx],target[idx]
    for step in (1e-9,1e-10,1.5e-11):
        choices=[]
        for i in range(-24,25):
            for j in range(-40,41):
                trial=c.copy()
                trial[4:]+=[i*step,j*step*3]
                changes=np.count_nonzero(estimate(grid,trial)!=labels)
                choices.append((changes,abs(i)+abs(j),trial))
        c=min(choices,key=lambda t:t[:2])[2]
        print("step",step,"full mismatches",np.count_nonzero(estimate(r,c)!=target))
    print("derived",c.tolist())
    check(np.array_equal(c,np.asarray(COEFFICIENTS,dtype="f")),"calibration changed")


def native():
    x=-torch.randn(1_000_000,generator=torch.Generator().manual_seed(426))*5
    target=torch.nn.functional.silu(x).numpy()
    high=torch.nn.functional.silu(x.double()).numpy()
    g=Graph(checked_math=True)
    value=g.input("x",x.shape,"float32")
    g.outputs["0"]=g.point("silu",value)
    apply(g,"refined")
    with tempfile.TemporaryDirectory(dir="build/capture") as tmp:
        root=Path(tmp)/"image"
        build(g,root,archive=True)
        for device in ("cpu","gpu"):
            p=subprocess.run([root/"run",device],input=x.numpy().tobytes(),capture_output=True,check=True)
            a=np.frombuffer(p.stdout,"<f4")
            check(a.shape==target.shape and np.isfinite(a).all(),"invalid output")
            peak=np.abs(a-target).max()
            print(device,p.stderr.decode().strip(),"different",int(np.count_nonzero(a!=target)),
                  "of",len(a),"peak",float(peak),"peak vs fp64",float(np.abs(a-high).max()))
            check(peak<1e-5 and np.abs(a-high).max()<1e-5,"SiLU drift")


if __name__=="__main__":
    torch.set_num_threads(2)
    print("torch",torch.__version__,"numpy",np.__version__)
    calibrate()
    native()
