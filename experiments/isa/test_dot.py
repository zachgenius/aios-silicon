"""E133. A separately rounded dot product absent from the compiler corpus."""
from pathlib import Path
from tempfile import TemporaryDirectory
from native import emit,assemble
from image import entry
from probes import folder
from probes import check,replay,rows


def test(dst):
    corpus=[entry(p.read_bytes())[1] for name in ("latest","variants")
            for p in folder(name).glob("*.archive")]
    check(len(corpus)==41 and assemble("mma") not in corpus,"need unseen separated dot")
    check(assemble("fused_dot") in corpus and assemble("aaa") in corpus,"missing controls")
    x=rows(133)
    # (1+u)(1-u) rounds to 1 in FP32 here. Contracting the add keeps -u^2.
    for i in range(64):
        u=2.0**(-13-i%4)
        x[i]=(1+u,1-u,-1.,1.)
    outputs={}
    for base,expr in [("aaa","mma"),("maa","fused_dot"),("mmm","aaa")]:
        lib,_,path=emit(dst,base,expr)
        y,msg=replay(lib,path,x)
        outputs[expr]=y
        for i,(a,b,c,d) in enumerate(x):
            expected=(a+b)+(c+d) if expr=="aaa" else (0. if expr=="mma" and i<64 else a*b+c*d)
            check(y[i]==expected,f"{expr} row {i} {y[i]} vs {expected}")
        print(expr,assemble(expr)[18:-18].hex(),msg,"exact",len(y),"first",y[0])
    ref=folder("variants")
    stock,_=replay(ref/"mma.metallib",ref/"mma.archive",x)
    check(stock==outputs["fused_dot"],"stock contraction")
    check(sum(a!=b for a,b in zip(stock,outputs["mma"],strict=True))==64,"rounding discriminator")
    print("PASS separate dot unseen in 41 mains, 64 rounding witnesses vs compiler, 195 dyadic matches")


if __name__=="__main__":
    with TemporaryDirectory(dir="build/isa") as tmp:
        test(Path(tmp))
