"""E405. Reproduce paired latency and confirm complete held-out blocks offline."""
from math import isfinite
from pathlib import Path
from statistics import median
import json
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from peer_review import read

WIDTHS=(4,8)


def modes(b):
    if b not in WIDTHS:
        raise ValueError("width")
    return ("branch_width","depth","branch_mm" if b==4 else "branch_reg","default")


def schedule(b,reverse):
    engines=modes(b)
    for r in range(4):
        for j in range(8):
            i=(j+3*r)%8
            order=[engines[(i+r+a)%4] for a in (0,1,3,2)]
            for m in order[::-1] if reverse else order:
                yield b,r,i,m


def report(rows,reverse):
    expected=[s for b in WIDTHS for s in schedule(b,reverse)]
    if [tuple(x[:4]) for x in rows]!=expected:
        raise ValueError("order or coverage")
    data={}
    for b,r,i,m,t in rows:
        if len(t)!=3 or not all(isfinite(v) and v>0 for v in t) or t[1]>t[0]+0.001:
            raise ValueError("duration")
        data[b,r,i,m]=t
    for b in WIDTHS:
        print("width",b,*modes(b))
        for field,metric in enumerate(("client","native","gpu")):
            cols=[[data[b,r,i,m][field] for i in range(8) for r in range(4)]
                  for m in modes(b) if field!=2 or m!="default"]
            print(metric,"ms",*(round(median(c),4) for c in cols),"selected/peer",
                  *(round(median(x/y for x,y in zip(cols[0],c)),4) for c in cols[1:]),
                  "wins",*(sum(x<y for x,y in zip(cols[0],c)) for c in cols[1:]))
    print("PASS",len(rows),"held-out timings")


def validate_checks(t):
    checks=re.findall(r"^verified ([48]) (\d+) \d+ llama exact (True|False)$",t,re.M)
    if checks!=[(str(b),str(i),"True") for b in WIDTHS for i in range(8)]:
        raise ValueError("missing or unequal held-out trajectories")


def replay(path):
    t=read(path)
    rev,=re.findall(r"^reverse ([01])$",t,re.M)
    if "ready True" not in t or "PASS 256 held-out timings" not in t:
        raise ValueError("incomplete trial")
    t=t.split("BEGIN held run\n")[1]
    validate_checks(t)
    counts=re.findall(r"jobs=(\d+) submissions=(\d+) waits=(\d+) branches=(\d+)",t)
    if counts!=[("40","40","40",str(40*b)) for b in WIDTHS for _ in range(3)]:
        raise ValueError("worker accounting")
    report([json.loads(s[7:]) for s in t.splitlines() if s.startswith("sample ")],int(rev))


if __name__=="__main__":
    replay(sys.argv[1])
