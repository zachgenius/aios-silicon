"""Review complete sibling sets from a recorded run, without loading a model."""
from itertools import permutations
from pathlib import Path
from statistics import median
import json
import math
import sys

ENGINES=("generate","fork_generate","rank_generate")
ORDERS=list(permutations(ENGINES))
SHAPES=((48,8,1),(47,4,4),(32,8,4),(15,4,8))
PANEL=(0,1,2,3,6,7,8,9)


def schedule(r):
    ids=PANEL[r:]+PANEL[:r]
    return ids[::-1] if r%2 else ids


def review(rows):
    expected=[(r,key,i) for r,order in enumerate(ORDERS) for key in order for i in schedule(r)]
    if [tuple(row[:3]) for row in rows]!=expected:
        raise ValueError("incomplete or reordered trials")
    data={}
    for r,key,i,shape,t in rows:
        if tuple(shape)!=SHAPES[i%6] or len(t)!=3 or not all(math.isfinite(x) and x>0 for x in t):
            raise ValueError("shape or timing")
        data[r,key,i]=t
    for j,shape in enumerate(SHAPES):
        pairs=[[data[r,key,i] for key in ENGINES] for r in range(6) for i in (j,j+6)]
        for col,name in enumerate(("wall","worker","gpu")):
            a,b,c=zip(*[[x[col] for x in p] for p in pairs])
            print("shape",*shape,name,"ms",*(round(median(v),4) for v in (a,b,c)),
                  "replay/explicit",round(median(x/y for x,y in zip(a,b)),4),
                  "replay/auto",round(median(x/z for x,z in zip(a,c)),4),
                  "auto wins",sum(x>z for x,z in zip(a,c)),"of",len(c),
                  "auto minus explicit ms",round(median(z-y for y,z in zip(b,c)),4))


def audit(path):
    lines=Path(path).read_text().splitlines()
    if ("Clean working tree" not in lines or lines[-1:]!=["Suite exit=0"] or
            lines[-2:-1]!=["PASS all roots and continuation IDs matched the verified panel"]):
        raise ValueError("unclean or incomplete run")
    expected=[key+(" jobs=56 submissions=56 waits=56" if key=="generate" else
                   " fork jobs=9 submissions=9 waits=9 branches=56 backup=22222848")
              for order in ORDERS for key in order]
    if [s for s in lines if " jobs=" in s]!=expected:
        raise ValueError("worker counts")
    review([json.loads(s[9:]) for s in lines if s.startswith("branches ")])


if __name__=="__main__":
    audit(sys.argv[1])
