"""Offline matched-request review for grouped generation at multiple depths."""
from itertools import permutations
from pathlib import Path
from statistics import median
import json
import math
import sys

SHAPES=((32,8,4),(15,4,8),(47,4,4),(48,8,1))
GROUPS=(("rank","depth"),("rank","separate","depth"))


def schedule(modes):
    orders=list(permutations(modes))
    ids=(0,1,2,7,8,9) if len(modes)==2 else (3,10)
    for r in range(6):
        for s in range(len(ids)):
            i=ids[(s+r)%len(ids)]
            for m in orders[(r+i)%len(orders)]:
                yield r,i,m


def review(rows):
    plan=[(r,i,m,SHAPES[i%7]) for modes in GROUPS for r,i,m in schedule(modes)]
    if [(r,i,m,tuple(shape)) for r,i,m,shape,t in rows]!=plan:
        raise ValueError("timing order or shape")
    times={}
    for r,i,m,_,t in rows:
        if len(t)!=3 or not all(math.isfinite(x) and x>0 for x in t):
            raise ValueError("duration")
        times[r,i,m]=t
    for j,shape in enumerate(SHAPES):
        for col,kind in enumerate(("wall","native","gpu")):
            for control in (("rank","separate") if j==3 else ("rank",)):
                pairs=[(times[r,i,control][col],times[r,i,"depth"][col])
                       for r in range(6) for i in (j,j+7)]
                a,b=zip(*pairs)
                print("shape",*shape,kind,control,"vs depth ms",round(median(a),4),round(median(b),4),
                      "ratio",round(median(x/y for x,y in pairs),4),
                      "wins",sum(x>y for x,y in pairs),"of",len(pairs))


def replay(path):
    lines=Path(path).read_text().splitlines()
    expected=[]
    for modes,jobs,branches in zip(GROUPS,(37,13),(200,104)):
        for m in reversed(modes):
            backup=22222848 if m=="rank" and jobs==37 else 0
            expected.append(f"{m}_generate fork jobs={jobs} submissions={jobs} waits={jobs} "
                            f"branches={branches} backup={backup}")
    if ("Clean working tree" not in lines or lines[-2:]!=["PASS exact timed depth outputs","Suite exit=0"]
        or [s for s in lines if " jobs=" in s]!=expected):
        raise ValueError("incomplete run or worker counts")
    review([json.loads(s[6:]) for s in lines if s.startswith("depth ")])


if __name__=="__main__":
    replay(sys.argv[1])
