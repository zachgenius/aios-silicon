"""E129. Change one arithmetic choice at a time. Hold out four-lane expressions."""
import sys
from itertools import product
import operator
from probes import OPS,SOURCE,DRIVER,Path,subprocess,slices,folder,rows,replay,check
from image import entry

FN={"+":operator.add,"-":operator.sub,"*":operator.mul}


def controls(root):
    code={}
    for k in OPS:
        raw=(root/(k+".archive")).read_bytes()
        p,code[k]=entry(raw)
        print(k,"entry",p,"size",len(code[k]),"main",code[k].hex())
    check(code["repeat"]==code["add"],"unstable code")
    for suffix in ("","xz","zw"):
        a=code["add"+suffix]
        for op in ("mul","sub"):
            b=code[op+suffix]
            delta=[(i,x^y) for i,(x,y) in enumerate(zip(a,b,strict=True)) if x!=y]
            print("add to",op+suffix,"(offset, xor)",delta)
            check(len(delta)==1,"ambiguous change")
    print("PASS repeated entry and isolated binary changes")


def variants(root):
    for ops in product(FN,repeat=3):
        x,y,z=ops
        name="".join({"+":"a","-":"s","*":"m"}[k] for k in ops)
        expr=f"(a.x{x}a.y){z}(a.z{y}a.w)"
        src=root/(name+".metal")
        arc=root/(name+".archive")
        lib=root/(name+".metallib")
        src.write_text(SOURCE.replace("EXPR",expr))
        subprocess.run([DRIVER,"build",src,arc],check=True,timeout=30)
        raw=arc.read_bytes()
        pos,n=slices(raw)[0x1000017,13]
        lib.write_bytes(raw[pos:pos+n])
        data=rows(13)
        out,_=replay(lib,arc,data)
        check(all(actual==FN[z](FN[x](a,b),FN[y](c,d)) for actual,(a,b,c,d)
                  in zip(out,data,strict=True)),name)
        _,main=entry(raw)
        print(name,"length",len(main),"main",main.hex())
    print("PASS 27 four-lane reference expressions with 259 exact rows each")


if __name__=="__main__":
    controls(folder("latest"))
    variants(Path(sys.argv[1]))
