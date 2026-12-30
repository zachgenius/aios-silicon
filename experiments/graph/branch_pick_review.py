"""Offline E406 stage and matched latency audits. No model or Metal required."""
from math import isfinite
from pathlib import Path
from statistics import median
import json
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from peer_review import read
from branch_pick_order import MODES,schedule


def verify_timing(t):
    if len(t)!=3 or not all(isfinite(x) and x>0 for x in t) or t[1]>t[0]+0.001:
        raise ValueError("timing")


def widths(rev):
    return (4,8) if rev else (8,4)


def med(xs):
    return round(median(xs),5)


def check_stage(line,job,b,gpu):
    j,width,n=map(int,line[:3])
    span,gap,*values=map(float,line[3:])
    mode=j%3
    if (j,width,n)!=(job,b,(1,3,307)[mode]) or len(values)!=7:
        raise ValueError("stage order")
    if not all(isfinite(x) and x>=0 for x in (span,gap,*values)) or not 0<span<gpu:
        raise ValueError("stage timing")
    if abs(sum(values)+gap-span)>0.00001:
        raise ValueError("stage total")
    if {i for i,v in enumerate(values) if v>0}!=({0},{1,5,6},{2,3,4,5,6})[mode]:
        raise ValueError("stage coverage")
    return [span,gap,*values]


def meter(rows,lines,rev):
    expected=[(b,j//3,j%3,(0 if b==8 else 1)+4*((j//3+rev)%2))
              for b in widths(rev) for j in range(27)]
    if [tuple(r[:4]) for r in rows]!=expected:
        raise ValueError("meter schedule")
    samples={}
    for l,(b,i,part,j,base,probe) in zip(lines,rows,strict=True):
        verify_timing(base)
        verify_timing(probe)
        v=check_stage(l,3*i+part,b,probe[2])
        if i:
            samples.setdefault((b,part),[]).append([*v,probe[2]-base[2]])
    print("span gap whole body projections bank-touch other head selection paired-GPU-delta (ms)")
    for key,group in samples.items():
        print("meter",*key,"n",len(group),*map(med,zip(*group,strict=True)))


def selection(rows,rev):
    if [tuple(row[:4]) for row in rows]!=[(b,*s) for b in widths(rev) for s in schedule(rev)]:
        raise ValueError("selection schedule")
    times={}
    for b,r,j,m,t in rows:
        verify_timing(t)
        times[b,r,j,m]=t
    for b in (4,8):
        for tag,indices in (("fixed",range(2)),("held",range(2,10))):
            for idx,label in enumerate(("client","native","gpu")):
                modes=MODES[:2] if idx==2 else MODES
                cols=[[times[b,r,j,m][idx] for j in indices for r in range(3)] for m in modes]
                print(tag,b,label,"n",len(cols[0]),"ms",*map(med,cols),"vs width, llama",
                      *(med(x/y for x,y in zip(cols[0],z)) for z in cols[1:]),
                      "wins",*(sum(x<y for x,y in zip(cols[0],z)) for z in cols[1:]),
                      "ms saved per level vs width",
                      med((y-x)/(8 if b==4 and tag=="fixed" else 4) for x,y in zip(*cols[:2])))


def replay(path):
    raw=read(path)
    reverse,=re.findall(r"^reverse ([01])$",raw,re.M)
    rev=int(reverse)
    if "ready True" not in raw:
        raise ValueError("control did not pass")
    sampled="BEGIN measured run" in raw
    t=raw.split("BEGIN measured run" if sampled else "BEGIN selection")[1]
    count=27 if sampled else 40
    if re.findall(r"jobs=(\d+) submissions=(\d+) waits=(\d+) branches=(\d+)",t)!=[
            (str(count),)*3+(str(b*count),) for b in widths(rev) for _ in range(2)]:
        raise ValueError("job accounting")
    rows=[json.loads(s[6:]) for s in t.splitlines() if s.startswith("trial ")]
    print("source",raw.splitlines()[1],"reverse",rev)
    if sampled:
        if t.count("categories 186 92 365 1")!=2 or "PASS 54 pairs" not in t:
            raise ValueError("category coverage")
        meter(rows,[s.split()[1:] for s in t.splitlines() if s.startswith("level ")],rev)
    else:
        if "PASS 180 exact" not in t:
            raise ValueError("selection incomplete")
        selection(rows,rev)
    print("PASS paired audit")


if __name__=="__main__":
    for name in sys.argv[1:]:
        replay(name)
