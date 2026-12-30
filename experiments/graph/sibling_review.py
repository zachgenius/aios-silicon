"""Offline E399 review. Compare matched calls within each balanced round."""
from itertools import permutations
from pathlib import Path
from statistics import median
import json
import math
import sys

MODES=("rank","shared","separate")
ORDERS=list(permutations(MODES))
LENGTHS=(48,15,32,47,1,56)


def order(r):
    return [(r+(i if r%2 else -i))%12 for i in range(12)]


def review(rows,close=False):
    blocked=[(r,m,i,LENGTHS[i%6]) for r,ms in enumerate(ORDERS) for m in ms for i in order(r)]
    adjacent=[(r,m,i,LENGTHS[i%6]) for r in range(6) for i in order(r) for m in ORDERS[(r+i)%6]]
    if [tuple(x[:4]) for x in rows]!=(adjacent if close else blocked):
        raise ValueError("wrong order, prompt or worker")
    t={}
    for r,m,i,n,v in rows:
        if len(v)!=3 or not all(math.isfinite(x) and x>0 for x in v):
            raise ValueError("invalid duration")
        t[r,m,i]=v
    for j,n in enumerate(LENGTHS):
        for col,kind in enumerate(("wall","host","gpu")):
            triples=[[t[r,m,i][col] for m in MODES] for r in range(6) for i in (j,j+6)]
            a,b,c=zip(*triples)
            print("prefix",n,kind,"ms",*(round(median(z),4) for z in (a,b,c)),
                  "serial/shared",round(median(x/y for x,y in zip(a,b)),4),
                  "wins",sum(y<x for x,y in zip(a,b)),
                  "separate/shared",round(median(x/y for x,y in zip(c,b)),4),
                  "wins",sum(y<x for x,y in zip(c,b)),
                  "serial/separate",round(median(x/y for x,y in zip(a,c)),4))


def summarize(rows):
    # Call only after validating the entire order. Each ratio matches the
    # same prompt and same round, even when worker sessions are separate.
    times={(r,i,m):v[0] for r,m,i,n,v in rows}
    print("overall wall ms",*(round(median(v[0] for _,m,_,_,v in rows if m==mode),3) for mode in MODES))
    for a,b in (("rank","separate"),("rank","shared"),("separate","shared")):
        ratios=[times[r,i,a]/times[r,i,b] for r in range(6) for i in range(12)]
        print(a+"/"+b,round(median(ratios),4),"wins",sum(q>1 for q in ratios),"of",len(ratios))


def replay(path):
    lines=Path(path).read_text().splitlines()
    close="schedule adjacent" in lines
    expected=([m+"_generate fork jobs=37 submissions=37 waits=37 branches=296 backup=0"
               for m in reversed(MODES)]*2 if close else
              [m+"_generate fork jobs=13 submissions=13 waits=13 branches=104 backup=0"
               for ms in ORDERS for m in ms])
    if ("Clean working tree" not in lines or lines[-2:]!=["PASS exact timed branch sets","Suite exit=0"] or
        [s for s in lines if " jobs=" in s]!=expected):
        raise ValueError("worker counts or incomplete run")
    rows=[json.loads(s[8:]) for s in lines if s.startswith("sibling ")]
    review(rows,close)
    summarize(rows)


if __name__=="__main__":
    replay(sys.argv[1])
