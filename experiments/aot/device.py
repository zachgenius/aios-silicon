"""Read only our local M3 Max compiler output. No private driver calls."""
import hashlib
from pathlib import Path
import struct


def check(ok):
    if not ok:
        raise ValueError("unexpected M3 Max archive layout")


def section(obj,segment,section):
    magic,cpu,model,_,count,span=struct.unpack_from("<6I",obj)
    check((magic,cpu,model)==(0xfeedfacf,0x1000013,0x1a3) and span<=len(obj)-32)
    pos=32
    for _ in range(count):
        cmd,n=struct.unpack_from("<II",obj,pos)
        check(n>=8 and pos+n<=32+span)
        if cmd==25:
            ns,=struct.unpack_from("<I",obj,pos+64)
            check(72+80*ns<=n)
            for i in range(ns):
                a,b,_,size,off=struct.unpack_from("<16s16sQQI",obj,pos+72+80*i)
                if a.rstrip(b"\0")==section and b.rstrip(b"\0")==segment:
                    check(0<size<=len(obj)-off)
                    return obj[off:off+size]
        pos+=n
    raise ValueError(section)


def read(folder):
    root=Path("build/aot")/folder
    raw=(root/"qwen.archive").read_bytes()
    magic,n=struct.unpack_from(">II",raw)
    check(magic==0xcbfebabe and n<32)
    slices={}
    for j in range(n):
        cpu,model,off,size,_=struct.unpack_from(">5I",raw,8+20*j)
        check(0<size<=len(raw)-off)
        slices[cpu,model]=raw[off:off+size]
    check(slices[0x1000017,13]==(root/"qwen.metallib").read_bytes())
    native=slices[0x1000013,0x1a3]
    compute=section(native,b"__TEXT",b"__compute")
    tag=struct.pack("<III",0xfeedfacf,0x1000013,0x1a3)
    starts=[i for i in range(0,len(compute),16) if compute.startswith(tag,i)]
    check(len(starts)==20 and starts[0]==0)
    objects=[section(compute[a:b],b"__TEXT",b"__text") for a,b in zip(starts,starts[1:]+[len(compute)])]
    print(folder,"G15S bytes",len(native),"compute",len(compute),"objects",len(objects),
          "code bytes",sum(map(len,objects)),"unique",len(set(objects)))
    print("archive",hashlib.sha256(raw).hexdigest(),"text lengths",list(map(len,objects)))
    return set(objects)


if __name__=="__main__":
    a=read("qwen")
    b=read("8b")
    print("identical native text sections across profiles",len(a&b))
    check(a!=b)
    print("PASS compiled library and device slices for both profiles")
