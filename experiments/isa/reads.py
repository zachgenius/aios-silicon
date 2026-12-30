"""E137. Compare matched bounded input layouts and arithmetic in our own programs."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from image import entry
from probes import DRIVER,check,folder,slices

# (m,k,n,left batches,right batches,padded width,linear)
CASES=[(1,1024,2048,1,1,2048,1),(1,32,32,1,1,32,1),
       (5,32,32,1,1,32,1),(5,32,37,1,1,32,1),(5,37,32,1,1,128,1),
       (5,5,8,4,4,8,0),(5,8,5,4,4,8,0)]


def source(s,ops):
    m,k,n,ba,bb,width,linear=s
    left="0" if ba==1 else f"(o/{m*n})*{m*k}"
    right="0" if bb==1 else f"(o/{m*n})*{n*k}"
    col=f"(o%{n})*{k}+j" if linear else f"j*{n}+o%{n}"
    step=1 if linear else n
    p,q,r=ops
    return f"""#include <metal_stdlib>
using namespace metal;
kernel void probe(device const float* a [[buffer(0)]],device float* y [[buffer(1)]],
                  device const float* b [[buffer(2)]],uint i [[thread_position_in_grid]]){{
    uint o=i/{width//2}, j=i%{width//2}*2;
    uint l={left}+(o/{n}%{m})*{k}+j, h={right}+{col};
    float x=j<{k}?a[l]:0, z=j<{k}?b[h]:0;
    float u=j+1<{k}?a[l+1]:0, v=j+1<{k}?b[h+{step}]:0;
    y[i]=(x{p}z){r}(u{q}v);
}}
"""


def compile_control(root,key,src):
    code=root/(key+".metal")
    arc=root/(key+".archive")
    code.write_text(src)
    subprocess.run([DRIVER,"build",code,arc],check=True,timeout=30)
    raw=arc.read_bytes()
    pos,n=slices(raw)[0x1000017,13]
    return raw,raw[pos:pos+n],entry(raw)[1]


def delta(a,b):
    return [(i,x^y) for i,(x,y) in enumerate(zip(a,b,strict=True)) if x!=y]


def survey(root):
    for op in ("add","mul","sub"):
        a,b=[entry((folder("latest")/(op+key+".archive")).read_bytes())[1] for key in ("","zw")]
        print(op,"xy->zw",delta(a,b))
    for i,s in enumerate(CASES):
        print("shape",s)
        for j,ops in enumerate(("+++","++*","*+*","+**","***","**+")):
            _,_,main=compile_control(root,f"sample{i}-{j}",source(s,ops))
            print(ops,len(main),main.hex() if j==0 else main[-48:].hex())
    print("PASS compiled bounded layout controls for",len(CASES),"shapes")


if __name__=="__main__":
    with TemporaryDirectory(dir="build/isa") as tmp:
        survey(Path(tmp))
