"""E409. Resolve every use before replacing BF16 slots in the compiled image."""
from bisect import bisect_right
from collections import Counter
from pathlib import Path
import json
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from panel_probe import ROOT,check,digest,table,verify
from panel_check import PROOF,pins

ONE=ROOT/"one_current"


def ops(label):
    text=(ROOT/(label+".inc")).read_text()
    count=4 if label in ("graph","tile","depth") else 3
    pat=r"\{"+r"(-?\d+),"*count+r"\{([\dA-Z_,]+)\}\}"
    cap=0
    for line in text.splitlines():
        m=re.match(r"constexpr Command code(\d+)\[\]",line)
        if m:cap=int(m[1])
        for row in re.findall(pat,line):
            fields=tuple(map(int,row[:-1]))
            args=tuple(None if v=="SIZE_MAX" else int(v) for v in row[-1].split(","))
            yield cap,fields,args


def inventory():
    verify()
    check(json.loads(PROOF.read_text())["workers"]==pins(),"E408 drift")
    pitch,items=table()
    target={off:(m,k) for m,k,off,_ in items}
    starts=sorted(target)
    check(len(starts)==len(items) and starts[0]>=508559360,"weight alias")
    ends=[o+2*target[o][0]*target[o][1] for o in starts]
    check(all(a<=b for a,b in zip(ends,starts[1:]+[(ROOT/"data.bin").stat().st_size])),
          "overlapping slots")
    def inside(off):
        if off is None:return False
        i=bisect_right(starts,off)-1
        return i>=0 and off<ends[i]
    graph=list(ops("graph"))
    check(graph[0][2][0]==graph[-1][2][1]==0,"embedding tie")
    plans={}
    uses={}
    for name in ("graph","step","tile","sequence","depth"):
        seen={}
        for index,(n,fields,args) in enumerate(ops(name)):
            key,threads=fields[:2]
            if name=="graph":threads=fields[3]
            if name=="tile":key,threads=fields[1:3]
            refs=[j for j,off in enumerate(args) if inside(off)]
            if key<0 and name in ("sequence","step"):
                _,base,bindings=graph[-1-key]
                if refs or inside(bindings[1]):
                    check(args[1]==bindings[1],"reused binding")
            if key>=0:
                uses.setdefault((name,key),set()).add(bool(refs))
            if not refs:continue
            check(refs==[1] and args[1] in target,"unexpected packed port")
            off=args[1]
            m,k=target[off]
            paths=seen.setdefault(n,set())
            check(off not in paths,"duplicate projection")
            paths.add(off)
            if name in ("step","sequence") and key<0:
                continue
            if name=="depth":
                check(off==items[len(paths)-1][2] and fields[2]==771,"depth patch")
                continue
            if name=="tile":
                check(graph[fields[0]][2][1]==off and key>=0,"tile remap")
            prefix={"tile":"tile","sequence":"seq","graph":"op"}[name]
            width=1 if name=="graph" else 4 if name=="tile" else min(n,4)
            kind="vector"
            if n>=8 and min(m,k)>=(1024 if n>=32 else 128):
                width=8 if n<=16 else 16
                kind="matrix"
                check(threads==n*m*32//(width*width),"sequence matrix")
            else:
                check(threads==max(n,width)*m*32//width,"vector extent")
            spec=(kind,m,k,width)
            check(plans.setdefault((prefix,key),spec)==spec,"conflicting schedules")
        if name=="sequence":check(sorted(seen)==[2,4,8,16,32,64],"capacities")
        else:check(set(seen)=={0},"schedule")
        for n,paths in seen.items():
            if name=="tile":check(len(paths)==181,"tile coverage")
            else:check(paths==set(target),"missing weight")
            print("consumer",name,n,len(paths))
    check(all(len(flags)==1 for flags in uses.values()),"mixed-layout pipeline")
    print("shared bytes",sum(b-a for a,b in zip(starts,ends)),"pitch",pitch,
          "pipelines",dict(Counter((p,v[0]) for (p,_),v in plans.items())))
    return pitch,items,plans


if __name__=="__main__":
    inventory()
    print("PASS all weight references resolved")
