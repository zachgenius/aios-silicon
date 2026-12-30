"""E402. Audit the blocked panel, paired latencies and GPU-issued ranges offline."""
from itertools import permutations
from math import isfinite
from pathlib import Path
from statistics import median
import json
import sys

MODES=("depth","lean","halt")
ORDERS=list(permutations(MODES))
BLOCKS=((0,1,2,3,10,11),(4,5,6,7,8,9),(13,12,14,15,16,17))
GROUPS={"natural":range(8),"fixed":(8,10),"stagger":(9,11),"matched":(13,15,17),
        "stop1":(12,),"stop5":(14,),"stop9":(16,)}


def schedule(block,rev):
    for r in range(6):
        for j in range(6):
            i=block[(r+j)%6]
            modes=ORDERS[(r+i)%6]
            for mode in modes[::-1] if rev else modes:
                yield r,i,mode


def work(k,ns):
    b=len(ns)
    if b not in (4,8) or not all(1<=x<=k for x in ns) or b*k>=64:
        raise ValueError("bad shape")
    d=max(ns)
    # One selection per branch and one gate at the end of the level.
    return b*k,b*d,sum(ns),(645+b)*d+30*(d-1)


def audit(rows,rev):
    if [tuple(x[:3]) for x in rows]!=[v for block in BLOCKS for v in schedule(block,rev)]:
        raise ValueError("missing or reordered request")
    times={}
    shape={}
    for r,i,m,k,ns,t in rows:
        if len(t)!=3 or not all(isfinite(x) and x>0 for x in t):
            raise ValueError("duration")
        w=work(k,ns)
        if shape.setdefault(i,(k,ns))!=(k,ns):
            raise ValueError("changed stops")
        times[r,i,m]=t
    if [max(shape[i][1]) for i in (12,14,16)]!=[1,5,9]:
        raise ValueError("all-stop targets")
    return times,shape


def report(rows,rev):
    times,shape=audit(rows,rev)
    for key,ids in GROUPS.items():
        print("work",key,"scheduled issued useful commands",
              *map(sum,zip(*(work(*shape[i]) for i in ids))))
        for j,kind in enumerate(("client","native","gpu")):
            a,b,c=zip(*[[times[r,i,m][j] for m in MODES] for i in ids for r in range(6)])
            print(key,kind,"n",len(a),"ms",*(round(median(z),4) for z in (a,b,c)),
                  "E400/gate",round(median(x/y for x,y in zip(a,c)),4),
                  "E401/gate",round(median(x/y for x,y in zip(b,c)),4),
                  "vs E401 ms",round(median(y-x for x,y in zip(b,c)),4),
                  "pct",round(median(100*(y/x-1) for x,y in zip(b,c)),3),
                  "wins",sum(y<x for x,y in zip(b,c)))


def replay(path):
    lines=Path(path).read_text().splitlines()
    if "Clean working tree" not in lines or lines[-2:]!=["PASS exact timed E402 outputs","Suite exit=0"]:
        raise ValueError("incomplete run")
    rev,=[int(s.split()[1]) for s in lines if s.startswith("reverse ")]
    if rev not in (0,1):raise ValueError("order")
    rows=[json.loads(s[7:]) for s in lines if s.startswith("sample ")]
    _,shape=audit(rows,rev)
    summaries=[]
    counts=[]
    for block in BLOCKS:
        b=len(shape[block[0]][1])
        counts.extend(f"{m}_generate fork jobs=37 submissions=37 waits=37 branches={37*b} backup=0"
                      for m in reversed(MODES))
        a,e,u,c=map(sum,zip(*(work(*shape[i]) for i in (block[0],*block*6))))
        summaries.append(f"halt_generate halt requested={a} executed={e} useful={u} commands={c}")
    if [s for s in lines if " jobs=" in s]!=counts or [s for s in lines if " halt requested=" in s]!=summaries:
        raise ValueError("worker totals or GPU command counts")
    report(rows,rev)


if __name__=="__main__":
    replay(sys.argv[1])
