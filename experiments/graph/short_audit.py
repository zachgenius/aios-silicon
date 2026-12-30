"""Compare actual linked instructions and bindings across the four prompt images."""
from hashlib import sha256
from pathlib import Path
import json
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from hybrid_replay import check
from sequence_paths import image,SHORT


def read(key):
    p=image(key)
    ref=image("chain")
    for f in ("step.inc","step.json","data.bin","graph.inc","tile.inc","resident.inc"):
        check((p/f).samefile(ref/f),"changed fallback "+f)
    header=(p/"sequence.inc").read_bytes()
    info=json.loads((p/"sequence.json").read_text())
    check(sha256(header).hexdigest()==info["source"],"schedule digest")
    src=header.decode()
    spread=re.findall(r"matrixKernel\[\]=\{([01,]+)\}",src)
    check(bool(spread)==(key=="spread"),"workgroup selector")
    flags=list(map(int,spread[0].split(","))) if spread else [0]*len(info["archives"])
    check(len(flags)==len(info["archives"]),"matrix flags")
    def library(i):
        return sha256((p/f"seq{i}.metallib").read_bytes()).hexdigest()
    libraries=[library(i) for i in range(len(flags))]
    data={}
    for part in src.split("constexpr Command code")[1:]:
        n,body=part.split("[]={",1)
        items=[]
        for line in body.split("};",1)[0].strip().splitlines():
            idx,threads,ports=line.strip(',')[1:].split(',',2)
            i=int(idx)
            items.append((libraries[i] if i>=0 else idx,int(threads),ports,flags[i] if i>=0 else 0))
        check(int(n) not in data and 0<len(items)<=8190,"program shape")
        data[int(n)]=items
    check(list(data)==info["widths"]==[2,4,8,16,32,64],"capacity list")
    return data


def main():
    workers={key:read(key) for key in SHORT}
    changes={"shared":[0,0,181,181,0,0],"narrow":[0,0,0,145,133,133],"spread":[0]*6}
    for key,counts in changes.items():
        for (n,baseline),count in zip(workers["tiled"].items(),counts,strict=True):
            items=workers[key][n]
            pairs=list(zip(baseline,items,strict=True))
            check(all(a[2]==b[2] for a,b in pairs),"different data bindings")
            diff=sum(a[:2]!=b[:2] for a,b in pairs)
            small=sum(x[3] for x in items)
            check(diff==count,"changed kernel count")
            if key=="spread":
                check(small=={2:0,4:0,8:145,16:145,32:133,64:133}[n],"workgroup coverage")
            print(key,n,len(items),"changes",diff,"bindings identical","single SIMD dispatches",small)
    print("PASS linked capacities, weights, feedback, matrix launch selection and binding coverage")


if __name__=="__main__":
    main()
