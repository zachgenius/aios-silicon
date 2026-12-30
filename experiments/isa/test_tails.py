"""E140. Exercise each source layout with last-element and cancellation probes."""
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from backend import compile_graph,check,pack
from ir import Graph
from reads import CASES


def test():
    g=Graph()
    inputs=[{},{}]
    expected=[[],[]]
    rng=np.random.default_rng(140)
    for i,(m,k,n,ba,bb,width,linear) in enumerate(CASES):
        x,y=f"a{i}",f"b{i}"
        a=g.input(x,(ba,m,k),"float32")
        b=g.input(y,(bb,n,k) if linear else (bb,k,n),"float32")
        g.outputs[str(i)]=g.matmul(a,b,linear=linear)
        for t in range(2):
            u=np.zeros(a.shape,dtype="f4")
            v=np.zeros((bb,n,k),dtype="f4")
            if t==0:
                # Only the very last valid column contributes. Odd widths have no partner.
                u[...,-1]=rng.integers(1,17,size=(ba,m))
                v[...,-1]=rng.integers(1,17,size=(bb,n))
                ref=u[...,-1,None]*v[:,None,:,-1]
            else:
                u[...,0]=1+2**-13
                u[...,1]=-1
                v[...,0]=1-2**-13
                v[...,1]=1
                ref=np.zeros((ba,m,n),dtype="f4")
            inputs[t][x]=u
            inputs[t][y]=v if linear else v.swapaxes(-1,-2).copy()
            expected[t].append(ref.tobytes())
    exe,count=compile_graph(g,direct=True)
    check(count==7,"layout count")
    a,b=[pack(g,x) for x in inputs]
    ref=b"".join(expected[0]+expected[1])
    for mode in ([],["--direct"],["--reuse"]):
        p=subprocess.run([exe,*mode],input=a+b,capture_output=True,timeout=60)
        print(mode,p.stderr.decode().strip())
        check(p.returncode==0 and p.stdout==ref,"last-column or rounding mismatch")
    for mode,payload,error in [("--direct",a[:-1],b"incomplete request"),
                               ("--compare",b"X",b"invalid path")]:
        p=subprocess.run([exe,mode],input=payload,capture_output=True,timeout=30)
        check(p.returncode==1 and not p.stdout and error in p.stderr,"invalid input accepted")
    with tempfile.TemporaryDirectory(dir=exe.parent) as tmp:
        d=Path(tmp)
        for f in exe.parent.iterdir():
            if f.name in ("run","data.bin") or f.suffix in (".archive",".metallib") and f.stem!="mma":
                (d/f.name).hardlink_to(f)
        p=subprocess.run([d/"run","--direct"],input=a+b,capture_output=True,timeout=30)
        check(p.returncode==0 and p.stdout==ref,"unexpected packed dependency")
        (d/"direct1.archive").unlink()
        p=subprocess.run([d/"run","--direct"],input=a,capture_output=True,timeout=30)
        check(p.returncode==1 and b"archive" in p.stderr and not p.stdout,"unexpected fallback")
    print("PASS",len(ref)//4,"values per path, last columns, cancellation, malformed requests and missing reader")


if __name__=="__main__":
    test()
