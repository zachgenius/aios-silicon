"""E128. Generate matched archives from simple arithmetic and replay them without source."""
import hashlib
from pathlib import Path
import struct
import subprocess
import sys

DRIVER=Path("build/isa/probe")
OPS={
    "add":"a.x+a.y", "mul":"a.x*a.y", "sub":"a.x-a.y",
    "addxz":"a.x+a.z","mulxz":"a.x*a.z","subxz":"a.x-a.z",
    "addzw":"a.z+a.w","mulzw":"a.z*a.w","subzw":"a.z-a.w",
    "fma":"fma(a.x,a.y,a.z)", "dot":"fma(a.x,a.y,a.z*a.w)",
    "pair":"(a.x+a.y)*(a.z-a.w)", "chain":"(a.x*a.y)+(a.z*a.w)",
    "repeat":"a.x+a.y",
}
SOURCE="""#include <metal_stdlib>
using namespace metal;
kernel void probe(device const float4* x [[buffer(0)]],device float* y [[buffer(1)]],
                  uint i [[thread_position_in_grid]]){
    float4 a=x[i];
    y[i]=EXPR;
}
"""


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def folder(key):
    return Path(Path("build/isa",key).read_text().strip())


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def slices(raw):
    check(8<=len(raw)<=8<<20,"archive length")
    magic,n=struct.unpack_from(">II",raw)
    check(magic==0xcbfebabe and 0<n<=16 and 8+20*n<=len(raw),"archive header")
    table={}
    for i in range(n):
        cpu,model,off,size,_=struct.unpack_from(">5I",raw,8+i*20)
        check(8+20*n<=off and 0<size<=len(raw)-off and (cpu,model) not in table,"slice")
        check(all(off>=p+q or off+size<=p for p,q in table.values()),"slice overlap")
        table[cpu,model]=(off,size)
    check((0x1000013,0x1a3) in table and (0x1000017,13) in table,"missing G15S or AIR")
    return table


def rows(seed=0):
    return [tuple(((i*p+q+seed*(j+3))%m-m//2)/8 for j,(p,q,m) in enumerate(
            [(37,3,127),(61,8,113),(19,9,107),(29,17,103)])) for i in range(259)]


def replay(lib,archive,x,miss=False):
    buf=b"".join(struct.pack("<4f",*r) for r in x)
    p=subprocess.run([DRIVER,"run",lib,archive],input=buf,capture_output=True,timeout=30)
    msg=p.stderr.decode().strip()
    if miss:
        check(p.returncode==2 and "strict pipeline rejected" in msg and not p.stdout,"miss: "+msg)
        print("mismatched library",msg)
        return
    check(p.returncode==0 and "strict hit" in msg and len(p.stdout)==4*len(x),msg)
    return struct.unpack("<259f",p.stdout),msg


def reference(key,r):
    a,b,c,d=r
    # Dyadic inputs and these depths make every result exactly representable.
    return dict(add=a+b,repeat=a+b,mul=a*b,sub=a-b,addxz=a+c,mulxz=a*c,subxz=a-c,
                addzw=c+d,mulzw=c*d,subzw=c-d,fma=a*b+c,dot=a*b+c*d,
                pair=(a+b)*(c-d),chain=a*b+c*d)[key]


def build(root):
    for name,expr in OPS.items():
        src=root/(name+".metal")
        arc=root/(name+".archive")
        lib=root/(name+".metallib")
        src.write_text(SOURCE.replace("EXPR",expr))
        subprocess.run([DRIVER,"build",src,arc],check=True,timeout=30)
        raw=arc.read_bytes()
        table=slices(raw)
        off,n=table[0x1000017,13]
        lib.write_bytes(raw[off:off+n])
        x=rows()
        actual,msg=replay(lib,arc,x)
        check(all(a==reference(name,r) for a,r in zip(actual,x,strict=True)),name)
        print(name,msg,"G15S bytes",table[0x1000013,0x1a3][1],"archive",digest(raw))
    replay(root/"mul.metallib",root/"add.archive",rows(),miss=True)
    print("PASS",len(OPS),"source-free replays with exact results and one strict rejection")


if __name__=="__main__":
    build(Path(sys.argv[1]))
