"""Audit full-step and matched incremental costs for two fixed prefixes."""
from pathlib import Path
import json
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from step_gap_order import schedule,SHAPES,ENGINES
from branch_pick_review import read,med,verify_timing


def audit(rows,rev):
    if [tuple(row[:5]) for row in rows]!=list(schedule(rev)):
        raise ValueError("order")
    times={}
    for i,r,n,k,m,t in rows:
        verify_timing(t)
        if not t[2]<t[1]:
            raise ValueError("native timing")
        times[i,r,n,k,m]=t
    return times


def compare(times,n,lo,hi):
    if not 0<lo<hi or (n,lo) not in SHAPES or (n,hi) not in SHAPES:
        raise ValueError("depth")
    def paired(m,index):
        return [(times[i,r,n,hi,m][index]-times[i,r,n,lo,m][index])/(hi-lo)
                for i in (0,1) for r in range(4)]
    a,z=[paired(m,0) for m in ENGINES]
    d=[x-y for x,y in zip(a,z,strict=True)]
    return [med(a),med(z),med(d),sum(x>0 for x in d),med(paired("aios",2)),
            med(paired("backend",2))]


def replay(path):
    raw=read(path)
    proof,=re.findall(r"^proof ([a-f0-9]{64})$",raw,re.M)
    rev,=map(int,re.findall(r"^reverse ([01])$",raw,re.M))
    if "ready True" not in raw:
        raise ValueError("control")
    body=raw.split("BEGIN step gap\n")[1]
    if (body.count("jobs=45 submissions=45 waits=45 branches=360 backup=0")!=2 or
        sorted(re.findall(r"^matched ([01]) 9$",body,re.M))!=["0","1"] or
        "PASS 144 matched requests" not in body):
        raise ValueError("coverage")
    prefixes=sorted(re.findall(r"^prefix ([01]) (.*)$",body,re.M))
    if len(prefixes)!=2 or any(len(json.loads(x))!=32 for _,x in prefixes):
        raise ValueError("prefix")
    times=audit([json.loads(s[6:]) for s in body.splitlines() if s.startswith("trial ")],rev)
    print(raw.splitlines()[1],"proof",proof,"reverse",rev)
    for n,k in SHAPES:
        cols=[[times[i,r,n,k,m][0] for i in range(2) for r in range(4)] for m in ENGINES]
        print("client ms",n,k,*map(med,cols),"wins",sum(a<b for a,b in zip(*cols)))
    print("input from to AIOS backend paired-delta slower/8 GPU backend-prefix-drift")
    for n in (8,32):
        for lo,hi in [(1,2),(2,3),(3,4),(1,4)]+([(4,7),(1,7)] if n==8 else []):
            print("step",n,lo,hi,*compare(times,n,lo,hi))
    print("PASS matched step review")
    return proof,prefixes,rev


if __name__=="__main__":
    (a,p,i),(b,q,j)=map(replay,sys.argv[1:])
    if a!=b or p!=q or (i,j)!=(0,1):
        raise ValueError("drift")
