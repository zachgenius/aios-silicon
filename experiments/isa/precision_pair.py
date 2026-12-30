"""E177. Co-locate both 8-byte weight fragments consumed by a lane at each K step."""
from pathlib import Path
import tempfile
from precision_verify import IMAGE,ROOT,settings,check,digest,cases,scores,schedule
from precision_build import GRAPH,compile_one,save,source,native
from project_check import benchmark,idle_required,CHOICE


def kernels():
    src=(GRAPH/"window.metal").read_text()
    pre=src[:src.index("kernel void appendRows")]
    pack=pre+src[src.index("kernel void weightFragments"):src.index("kernel void fragmentProduct")]
    check(pack.count("out[i]=")==1,"pack")
    pack=pack.replace("weightFragments","probe").replace("out[i]=",
        "out[(row/32)*8*z.k+k*8+(i%32)*2+(row/16)%2]=")
    _,prod=source("fp32")
    before="""        for(uint c=0;c<C;c++){
            bfloat4 p=b[(j+c*z.k)*4];"""
    check(prod.count(before)==1 and prod.count("const bfloat4* b")==2,"product")
    prod=prod.replace("const bfloat4* b","const uint4* b").replace("col*(z.k/4)","col*(z.k/8)")
    prod=prod.replace(before,"""        uint4 pair=b[j*4];
        for(uint c=0;c<C;c++){
            bfloat4 p=as_type<bfloat4>(c==0?pair.xy:pair.zw);""")
    return {"weightFragments":pack,"squareFragments":prod}


def build(path):
    # Keep this matched pair private to the square test. Other tile modes
    # expect the original 16-row panel order.
    check(CHOICE==512 and settings(CHOICE)["AIOS_TILE"]=="square","mode")
    shapes=schedule(IMAGE)
    check(all(off%16==0 for m,k,n,off in shapes),"alignment")
    programs=kernels()
    for p in IMAGE.iterdir():
        if p.stem not in programs and (p.name in ("data.bin","manifest.json","window")
                                      or p.suffix in (".archive",".metallib")):
            (path/p.name).hardlink_to(p)
    for key,src in programs.items():
        raw=compile_one(src)
        print(key,digest(raw))
        if key=="squareFragments":
            setup,body=native(raw)
            check(body!=native((IMAGE/(key+".archive")).read_bytes())[1],"unchanged")
            print("paired setup",len(setup),"main",len(body),digest(body))
        save(path,key,raw)


def main():
    idle_required()
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        path=Path(tmp)/"paired"
        path.mkdir()
        build(path)
        tests=cases()
        ref=scores(IMAGE,tests,4)
        got=scores(path,tests,4)
        check(ref.tobytes()==got.tobytes(),"paired layout drift")
        print("exact 52 vocabulary rows",list(map(len,tests)))
        benchmark(path)


if __name__=="__main__":
    main()
