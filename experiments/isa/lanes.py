"""E138. Select only a compiler-confirmed, in-bounds pair in the same float4."""
from pathlib import Path
from tempfile import TemporaryDirectory
from probes import check,folder,reference,replay,rows
from image import entry
from alu import envelope
from reads import delta


def lanes(dst):
    root=folder("latest")
    for op in ("add","mul","sub"):
        for src,tgt in (("","zw"),("zw","")):
            lib=root/(op+src+".metallib")
            base=root/(op+src+".archive")
            raw=base.read_bytes()
            pos,old=entry(raw)
            _,expected=entry((root/(op+tgt+".archive")).read_bytes())
            check(old.startswith(envelope(src or "xy")[0]),"source lanes")
            check(delta(old,expected)==[(14,1)],"unexpected lane layout")
            # Only the already observed low and high half of a single row.
            out=bytearray(raw)
            out[pos+14]^=1
            check(entry(bytes(out))==(pos,expected),"not identical to compiler entry")
            path=dst/(op+(tgt or "xy")+".archive")
            path.write_bytes(out)
            x=rows(138)
            x[0]=(1.,2.,4.,8.)
            x[-1]=(-2.,3.,-5.,9.)
            a,_=replay(lib,base,x)
            b,msg=replay(lib,path,x)
            c,_=replay(lib,base,x)
            check(a==c==tuple(reference(op+src,r) for r in x),"base")
            count=sum(u!=v for u,v in zip(a,b,strict=True))
            check(count>240 and b==tuple(reference(op+tgt,r) for r in x),"pair")
            print(op,src or "xy","->",tgt or "xy",msg,"distinct",count)
    print("PASS six bounded pair selections and original restores")


if __name__=="__main__":
    with TemporaryDirectory(dir="build/isa") as tmp:
        lanes(Path(tmp))
