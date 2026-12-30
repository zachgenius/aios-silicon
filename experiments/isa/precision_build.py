"""E174. Generate matched activation packing and product archives from the window kernel."""
from collections import Counter
from pathlib import Path
import re
import shutil
import tempfile
from causal_pack import GRAPH,compile_one,save
from image import entry
from probes import folder,digest,check

TYPES={"fp32":"float","copy":"float","bf16":"bfloat","fp16":"half"}
ROOT=Path("build/isa/precision")


def schedule(image):
    text=(image/"window.inc").read_text().split("tileOps[]=")[1].split(";")[0]
    codes=[tuple(map(int,s.split(","))) for s in re.findall(r"{([0-9,]+)}",text)]
    table=(image/"prefill.inc").read_text().split("Call calls[]=")[1].split(";")[0]
    calls=[tuple(map(int,s.split(","))) for s in re.findall(r"{([0-9,]+)}",table)]
    cut=max(j for j,c in enumerate(codes) if c[0]==1)+1
    counts=Counter()
    offsets={}
    for j,((op,m,k),args) in enumerate(zip(codes,calls,strict=True)):
        if op!=5:continue
        check(m%32==k%32==0 and len(args)==5,"square shape")
        counts[m,k]+=16 if j<cut else 1
        offsets.setdefault((m,k),args[1])
    check(sum(counts.values())==3076,"unexpected workload")
    return [(m,k,num,offsets[m,k]) for (m,k),num in sorted(counts.items())]


def source(kind,resident=False):
    src=(GRAPH/"window.metal").read_text()
    pre=src[:src.index("kernel void appendRows")]
    act=src[src.index("kernel void activationFragments"):src.index("kernel void weightFragments")]
    prod=src[src.index("template<uint R,uint C>"):src.index("BLOCK(wideFragments,")]
    prod+="BLOCK(probe,2,2)\n"
    t=TYPES[kind]
    act=act.replace("activationFragments","probe").replace("device float4* out",f"device {t}4* out")
    act=act.replace("out[i]=float4(","out[i]="+t+"4(float4(").replace("[1]);","[1]));")
    prod=prod.replace("const float4* a",f"const {t}4* a").replace("float4 p=a",f"{t}4 p=a")
    prod=prod.replace("simdgroup_float8x8 x[R*2]",f"simdgroup_matrix<{t},8,8> x[R*2]")
    if kind=="copy":
        prod=prod.replace("unroll_count(2)","unroll_count(4)")
    if resident:
        # Keep one block of both inputs live for the full reduction.
        prod=prod.replace("(j+r*z.k)*4","(r*z.k)*4").replace("(j+c*z.k)*4","(c*z.k)*4")
    return pre+act,pre+prod


def native(raw):
    for pc in (128,64,192):
        try:
            start,body=entry(raw,pc)
        except ValueError:
            continue
        return raw[start-pc:start],body
    raise ValueError("unsupported entry")


def main():
    image=folder("attention")
    root=Path(tempfile.mkdtemp(dir="build/isa",prefix="precision-")).resolve()
    for p in image.iterdir():
        if p.name=="data.bin":
            (root/p.name).hardlink_to(p)
        elif p.name=="manifest.json" or p.suffix in (".archive",".metallib",".inc"):
            shutil.copy2(p,root/p.name)
    shapes=schedule(root)
    with (root/"shapes.txt").open("w") as f:
        for row in shapes:
            print("m,k,calls,offset",*row)
            print(*row,file=f)
    stock=(root/"squareFragments.archive").read_bytes()
    for name in TYPES:
        act,product=source(name)
        raw=stock if name=="fp32" else compile_one(product)
        if name in ("fp32","copy"):
            check(native(raw)==native(stock),"identical control")
        else:
            check(native(raw)!=native(stock),"unchanged precision image")
        save(root,name+"Product",raw)
        save(root,name+"Pack",compile_one(act) if name not in ("fp32","copy")
             else (root/"activationFragments.archive").read_bytes())
        if name!="copy":
            save(root,name+"Resident",compile_one(source(name,True)[1]))
        setup,body=native(raw)
        print(name,"setup",len(setup),digest(setup),"main",len(body),digest(body))
        print(name,"matrix candidates",[(i,body[i:i+12].hex()) for i in range(len(body)-11)
                                        if body[i]==207 and body[i+10:i+12]==b"\x24\x01"][:18])
    save(root,"stream",compile_one("""#include <metal_stdlib>
using namespace metal;
kernel void probe(device const uint4* a [[buffer(0)]],device uint4* b [[buffer(4)]],
                  uint i [[thread_position_in_grid]]){b[i]=a[i];}
"""))
    ROOT.write_text(str(root)+"\n")
    print("PASS changed storage and native code with identical FP32 control")


if __name__=="__main__":
    main()
