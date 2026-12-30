"""Build a source-free window image. Only the three register adds are re-encoded."""
from pathlib import Path
import json
import re
import subprocess
import tempfile
from probes import check,folder,slices,DRIVER,digest
from image import entry
from reads import delta
from simd import FMA,REDUCE,PRODUCT,kernels

GRAPH=Path("experiments/graph")
REGS=((7,8,9,10),(8,12,10,11),(7,11,10,12))


def triple(regs,op,reverse):
    check(regs in REGS and op in ("+","*"),"unobserved register allocation")
    def binary(d,a,b):
        return bytes([9+16*d,1+2*a,56+(op=="*"),1+2*b])
    x,y,z,w=regs
    a,b=binary(0,x,y),binary(1,z,w)
    return (b+a if reverse else a+b)+binary(0,0,1)


def assemble(stock,product):
    _,a=entry(stock)
    start,b=entry(product)
    p=len(a)-58
    check(p>0 and delta(a,b)==[(p+j,1) for j in (2,6,10)],"arithmetic scope")
    matches=[r for r in REGS if a[p:p+12]==triple(r,"+",False) and b[p:p+12]==triple(r,"*",False)]
    check(len(matches)==1,"unknown reduction")
    # Both source pairs are live and disjoint from the two destinations.
    # Schedule the high pair first, leave the last add and SIMD collective fixed.
    regs=matches[0]
    code=triple(regs,"+",True)
    out=product[:start+p]+code+product[start+p+12:]
    check(entry(out)==(start,a[:p]+code+a[p+12:]) and code!=a[p:p+12],"unexpected image")
    return out,regs,code


def compile_one(source,*,indirect=False):
    with tempfile.TemporaryDirectory(dir="build/isa") as tmp:
        src=Path(tmp)/"program.metal"
        out=src.with_suffix(".archive")
        src.write_text(source)
        driver=DRIVER.with_name("probe_icb") if indirect else DRIVER
        check(driver.is_file(),"missing archive driver "+str(driver))
        subprocess.run([driver,"build",src,out],check=True,timeout=60)
        return out.read_bytes()


def save(root,key,raw):
    off,n=slices(raw)[0x1000017,13]
    (root/(key+".metallib")).write_bytes(raw[off:off+n])
    (root/(key+".archive")).write_bytes(raw)


def boundary(root):
    calls=json.loads((root/"step.json").read_text())
    # Inspect a residual path after the first cached attention and before the next.
    appends=[i for i,c in enumerate(calls) if c[0]=="index_copy"]
    check(len(appends)>=4 and appends[1]==appends[0]+1,"cache pair")
    residuals=[i for i in range(appends[1],appends[2]) if calls[i][0]=="add"]
    check(len(residuals)==2,"ambiguous residual boundary")
    first,last=residuals
    check(calls[first][2] in calls[last][1] and calls[last][2] in calls[last+1][1]
          and calls[last][3]==calls[0][3] and calls[last+1][0]=="rms_scale","residual consumer")
    print("cut",last+1,"shape",calls[last][3],"linear calls",sum(c[0]=="linear" for c in calls[:last+1]))
    return last+1


def build(root):
    lines=[f"constexpr unsigned blockEnd={boundary(root)};"]
    for prefix,name in [("step","graph.inc"),("pre","prefill.inc")]:
        flags=[]
        for i,src in kernels(root/name):
            key=prefix+str(i)
            raw=compile_one(src)
            save(root,key,raw)
            flag=FMA in src and REDUCE in src
            flags.append(int(flag))
            if flag:
                check(src.count(REDUCE)==1,"multiple reductions")
                alt=compile_one(src.replace(REDUCE,PRODUCT))
                native,regs,body=assemble(raw,alt)
                save(root,"native"+key,native)
                print(key,regs,"ALU",body.hex(),"main",digest(entry(native)[1]))
        lines.append(f"constexpr bool {prefix}Native[]={{"+",".join(map(str,flags))+"};")
        check(sum(flags)>0,"missing linear projections")
        print(prefix,len(flags),"projections",sum(flags))
    window=(GRAPH/"window.metal").read_text()
    control=(GRAPH/"replay.hpp").read_text().split('R"MSL(',1)[1].split(')MSL"',1)[0]
    code=window+"\n"+control
    names=re.findall(r"^kernel void (\w+)\(",code,re.M)+re.findall(r"^BLOCK\((\w+),",code,re.M)
    for name in names:
        # Rename only the selected entry. Keep the shared helpers in the same TU.
        src=code.replace("kernel void "+name+"(","kernel void probe(").replace("BLOCK("+name+",","BLOCK(probe,")
        save(root,name,compile_one(src))
    (root/"strict.inc").write_text("\n".join(lines)+"\n")
    print("PASS",len(names),"window and feedback pipelines, strict BF16 images built")


if __name__=="__main__":
    build(folder("decoder"))
