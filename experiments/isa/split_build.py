"""E183. Split the same packed K reduction into two output planes."""
from pathlib import Path
import tempfile
from precision_build import check,digest,source,folder,schedule,compile_one,save


def main():
    root=Path(tempfile.mkdtemp(dir="build/isa",prefix="split-")).resolve()
    base=folder("attention")
    for p in base.iterdir():
        if p.name=="data.bin" or p.stem in ("squareFragments","wideFragments","tallFragments",
                                           "weightFragments","activationFragments"):
            (root/p.name).hardlink_to(p)
    with (root/"shapes.txt").open("w") as f:
        for row in schedule(base):print(*row,file=f)
    _,src=source("fp32")
    check(src.count("uint g=i/32,row=")==1 and src.count("uint j=0;j<z.k;")==1,"square template")
    src=src.replace("uint g=i/32,row=","""uint part=(i/32)%2;
    o+=part*z.m*z.rows;
    uint g=i/64,row=""").replace("uint j=0;j<z.k;","uint j=part*(z.k/2);j<(part+1)*(z.k/2);")
    merge=src.split("template<uint R,uint C>")[0]+"""
kernel void probe(device const float4* input [[buffer(0)]],
                  device float4* out [[buffer(4)]],PARAM){
    out[i]=input[i]+input[i+z.rows*z.m/4];
}
"""
    for key,code in (("splitK",src),("splitMerge",merge)):
        raw=compile_one(code)
        save(root,key,raw)
        print(key,digest(raw))
    Path("build/isa/split").write_text(str(root)+"\n")


if __name__=="__main__":
    main()
