"""E147. Compare sign and reduction controls on a compiled SIMD loop."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from probes import check
from reads import compile_control,delta


def kernels(path):
    text=path.read_text().split('R"MSL(',1)[1].split(')MSL"',1)[0]
    header,*parts=text.split("kernel void k")
    for i,part in enumerate(parts):
        num,body=part.split("(",1)
        check(int(num)==i,"entry order")
        yield i,header+"kernel void probe("+body


FMA="acc=fma(x[j],v,acc);"
REDUCE="(acc.x+acc.y)+(acc.z+acc.w)"
PRODUCT=REDUCE.replace("+","*")


def survey(root,sign):
    seen=0
    for i,source in kernels(root/"graph.inc"):
        if FMA not in source:
            continue
        with TemporaryDirectory(dir="build/isa") as tmp:
            variant=source.replace(FMA,"acc=fma(-x[j],v,acc);") if sign else source.replace(REDUCE,PRODUCT)
            check(variant!=source,"missing control")
            mains=[compile_control(Path(tmp),str(j),s)[2]
                   for j,s in enumerate((source,variant))]
            a,b=mains
            print("projection",i,"bytes",len(a),len(b))
            if len(a)==len(b):
                changes=delta(a,b)
                print("changes",changes[:12],"count",len(changes))
                for p,_ in changes[:4]:
                    print(p,a[p-8:p+8].hex(),b[p-8:p+8].hex())
            if seen==0:print("main",a.hex())
            seen+=1
    check(seen>0,"no projection")
    print("PASS surveyed",seen,"BF16 kernels")


if __name__=="__main__":
    survey(Path("build/capture/e125"),"--sign" in sys.argv)
