"""Inspect first selections paired within a few requests across three workers."""
from collections import Counter
from itertools import permutations
from math import ceil
from pathlib import Path
from statistics import median
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from paired_review import launches
from held_review import check,times
from prefix_review import GOLD


def jobs(s):
    for j in range(4):
        for a in range(12):
            i=((a if j%2==0 else -a)+s+j)%12
            yield j,i,launches((s+i+j)%6)


def validate(rows):
    check([(s,j,i,tuple(v)) for s,j,i,v in rows]==
          [(s,j,i,order) for s in range(6) for j,i,order in jobs(s)],"interleave schedule")
    for i in range(12):
        orders=Counter(tuple(v) for _,_,k,v in rows if k==i)
        check(orders==Counter({p:4 for p in permutations(launches(0))}),"order coverage")
    for _,_,_,v in rows:
        for t in v.values():times(t)


def report(rows):
    validate(rows)
    for label,ns in (("width 8",(0,1)),("width 16",(2,3,4)),("control",(5,))):
        group=[(s,v) for s,_,i,v in rows if i%6 in ns]
        print(label,"ms base paired llama",
              *[round(median(v[e][0] for _,v in group),5) for e in launches(0)])
        for ref in ("base","llama"):
            d=[v["paired"][0]-v[ref][0] for _,v in group]
            ratios=[(s,100*(v["paired"][0]/v[ref][0]-1)) for s,v in group]
            session=[median(t for j,t in ratios if j==s) for s in range(6)]
            spread=sorted(abs(t) for _,t in ratios)[ceil(.75*len(group))-1]
            print("vs",ref,"paired ms",round(median(d),5),"paired %",
                  round(median(t for _,t in ratios),4),"wins",sum(t<0 for t in d),"of",len(d),
                  "p75 abs %",round(spread,4),"sessions",*[round(t,3) for t in session])


def load(path):
    lines=Path(path).read_text().splitlines()
    check("Clean working tree" in lines and lines[-1]=="Suite exit=0" and
          "prefix panel "+GOLD in lines and
          "PASS interleaved direct first selection, controls, IDs and request limits" in lines,
          "trace and live checks")
    check([s for s in lines if s.startswith("checked ")]==
          [f"checked {i} {e} requests 49 IDs 49" for r in range(6)
           for i,e in enumerate(launches(r))],"worker counts")
    return [json.loads(s.removeprefix("first_pair ")) for s in lines if s.startswith("first_pair ")]


if __name__=="__main__":
    check(len(sys.argv)>1,"supply trace paths")
    for path in sys.argv[1:]:report(load(path))
