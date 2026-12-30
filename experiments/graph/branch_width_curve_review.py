"""E405 paired full-request medians by branch depth."""
from math import isfinite
from pathlib import Path
from statistics import median
import json
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from peer_review import read


def shape(b):
    return ((0,4),(1,2,3,4)) if b==8 else ((1,5),(1,2,4,8))


def schedule(b):
    indices,depths=shape(b)
    for r in range(4):
        for k in depths[r:]+depths[:r]:
            for h,j in enumerate(indices):
                for m in (("default","aios") if (r+h+k)%2 else ("aios","default")):
                    yield j,k,r,m


def report(rows):
    if [tuple(row[:4]) for row in rows]!=[*schedule(8),*schedule(4)]:
        raise ValueError("order")
    values={}
    for j,k,r,m,t in rows:
        if len(t)!=3 or not all(isfinite(x) and x>0 for x in t) or t[1]>t[0]+0.001:
            raise ValueError("duration")
        values[j,k,r,m]=t[0]
    for b in (8,4):
        indices,depths=shape(b)
        for k in depths:
            a,d=zip(*[(values[j,k,r,"aios"],values[j,k,r,"default"]) for j in indices for r in range(4)])
            print("width",b,"steps",k,"client ms selected and llama",round(median(a),4),round(median(d),4),
                  "paired difference",round(median(x-y for x,y in zip(a,d)),4),"wins",sum(x<y for x,y in zip(a,d)))
    print("PASS",len(rows),"depth sweep requests")


if __name__=="__main__":
    t=read(sys.argv[1]).split("BEGIN depth sweep\n")[1]
    if re.findall(r"jobs=34 submissions=34 waits=34 branches=(\d+)",t)!=["272","136"]:
        raise ValueError("accounting")
    report([json.loads(s[7:]) for s in t.splitlines() if s.startswith("sample ")])
