"""Replay E407 slot order, job counts and matched wall, prefix and feedback timing."""
from pathlib import Path
import json
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from sampler_order import MODES,schedule
from branch_pick_review import med,verify_timing,widths,read


def audit(rows,rev,n):
    if [tuple(x[:4]) for x in rows]!=[(b,*s) for b in widths(rev) for s in schedule(rev,n)]:
        raise ValueError("trial order")
    times={}
    for b,r,j,m,t in rows:
        verify_timing(t)
        if not t[2]<t[1]:
            raise ValueError("prefix or GPU timing")
        times[b,r,j,m]=t
    return times


def replay(path):
    raw=read(path)
    proof,=re.findall(r"^proof ([a-f0-9]{64})$",raw,re.M)
    reverse,=re.findall(r"^reverse ([01])$",raw,re.M)
    rev=int(reverse)
    if "ready True" not in raw:
        raise ValueError("control")
    body=raw.split("BEGIN sampler\n")[1]
    n=10
    jobs=str(5*n)
    if (re.findall(r"jobs=(\d+) submissions=(\d+) waits=(\d+) branches=(\d+) backup=0",body)!=
        [(jobs,)*3+(str(b*5*n),) for b in widths(rev)] or
        re.findall(r"^verified (\d+) 10 matched$",body,re.M)!=list(map(str,widths(rev))) or
        "PASS 320 matched calls" not in body):
        raise ValueError("coverage")
    rows=[json.loads(s[6:]) for s in body.splitlines() if s.startswith("trial ")]
    times=audit(rows,rev,n)
    print(raw.splitlines()[1],"proof",proof,"reverse",rev)
    print("client ms",*MODES,"AIOS ratios and wins vs backend, spare, default")
    for b in (4,8):
        for tag,indices in (("fixed",range(2)),("held",range(2,10))):
            cases=[(b,r,j) for j in indices for r in range(4)]
            cols=[[times[c+(m,)][0] for c in cases] for m in MODES]
            print(tag,b,"n",len(cases),*map(med,cols),"ratio",
                  *(med(x/y for x,y in zip(cols[0],z)) for z in cols[1:]),
                  "wins",*(sum(x<y for x,y in zip(cols[0],z)) for z in cols[1:]))
            k=8 if b==4 and tag=="fixed" else 4
            for m in MODES[1:]:
                triples=[times[c+(m,)] for c in cases]
                print(m,"prefix",med(t[2] for t in triples),
                      "feedback/level",med((t[1]-t[2])/k for t in triples))
            print("paired backend minus spare ms",med(x-y for x,y in zip(cols[1],cols[2])))
    print("PASS matched comparison")
    return proof,rev


if __name__=="__main__":
    (a,i),(b,j)=map(replay,sys.argv[1:])
    if a!=b or (i,j)!=(0,1):
        raise ValueError("proof or order")
