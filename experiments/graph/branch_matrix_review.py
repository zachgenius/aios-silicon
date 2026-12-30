"""E404. Offline audit of matched full, one-step and incremental latencies."""
from math import isfinite
from pathlib import Path
from statistics import median
import json
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from peer_schedule import FORKS
from peer_review import read,summary

ENGINES=("branch_mm","depth","branch_reg","default")


def ready(samples):
    return (len(samples)==5 and all(isfinite(x) and x>0 for x in samples)
            and median(samples[1:])<140 and max(samples[1:])<160)


def schedule(width,reverse):
    if width not in (4,8):
        raise ValueError("branch width")
    rows=[j for j in range(8) if int(FORKS[j%4].split("/")[1])==width]
    for r in range(4):
        for i in rows[r:]+rows[:r]:
            order=[ENGINES[(r+i+offset)%4] for offset in (0,1,3,2)]
            for m in order[::-1] if reverse else order:
                pair=(i,) if i%4==3 else (i,i+8)
                for j in pair[::-1] if (r+i+reverse)%2 else pair:
                    yield r,j,m


def report(rows,reverse):
    expected=[a for w in (4,8) for a in schedule(w,reverse)]
    if [tuple(x[:3]) for x in rows]!=expected:
        raise ValueError("missing or reordered case")
    times={}
    for r,i,m,t in rows:
        if len(t)!=3 or not all(isfinite(x) and x>0 for x in t) or t[1]>t[0]+0.001:
            raise ValueError("invalid timing")
        times[r,i,m]=t
    print("ms in order",*ENGINES,"ratios matrix over each peer")
    for j,label in enumerate(FORKS):
        k=int(label.split("/")[-1])
        for metric,boundary in enumerate(("client","native","gpu")):
            modes=ENGINES[:3] if metric==2 else ENGINES
            def values(short):
                return [[times[r,i+8*short,m][metric] for m in modes] for i in (j,j+4) for r in range(4)]
            full=values(0)
            summary(label+" "+boundary+" full",full)
            if k>1:
                short=values(1)
                summary(label+" "+boundary+" first",short)
                summary(label+" "+boundary+" extra",
                        [[(a-b)/(k-1) for a,b in zip(x,y)] for x,y in zip(full,short)])
    print("PASS",len(rows),"timings and matched depths")


def replay(path):
    t=read(path)
    rev,=re.findall(r"^reverse ([01])$",t,re.M)
    if "PASS 224 timed requests" not in t:
        raise ValueError("incomplete")
    t=t.split("BEGIN matched run\n")[-1]
    counts=[tuple(map(int,x)) for x in re.findall(r"jobs=(\d+) submissions=(\d+) waits=(\d+) branches=(\d+)",t)]
    if counts!=[(36,36,36,144)]*3+[(27,27,27,216)]*3:
        raise ValueError("AIOS accounting")
    report([json.loads(s[7:]) for s in t.splitlines() if s.startswith("sample ")],int(rev))


if __name__=="__main__":
    replay(sys.argv[1])
