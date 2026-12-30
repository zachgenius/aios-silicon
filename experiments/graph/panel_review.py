"""Replay E408 diagnostic and full-request comparisons without a GPU."""
from pathlib import Path
from math import isfinite
import json
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from branch_pick_review import read,med,verify_timing
from panel_order import ENGINES,groups,depths,schedule


def differences(a,b):
    return [x-y for x,y in zip(a,b,strict=True)]


def diagnostic(raw,rev):
    if ("GPU Apple M3 Max matrices=186 bytes=995229696" not in raw or
        "verified 3199488 floats per variant" not in raw or "PASS matched internal projections" not in raw):
        raise ValueError("probe")
    times={}
    order=[]
    for line in raw.splitlines():
        if line.startswith("sample "):
            _,r,m,t=line.split()
            key=int(r),int(m)
            order.append(key)
            times[key]=float(t)
    expected=[(r,(r+(2-s if (r//3+rev)%2 else s))%3) for r in range(18) for s in range(3)]
    if order!=expected or not all(isfinite(t) and t>0 for t in times.values()):
        raise ValueError("probe schedule")
    cols=[[times[r,m] for r in range(18)] for m in range(3)]
    print("probe ms control panel duo",*map(med,cols))
    for name,col in zip(("panel","duo"),cols[1:]):
        saved=differences(cols[0],col)
        print(name,"saved",med(saved),"wins",sum(x>0 for x in saved),len(saved))


def audit(rows,rev):
    if [tuple(row[:5]) for row in rows]!=[(g,*s) for g in groups(rev) for s in schedule(g,rev)]:
        raise ValueError("panel order")
    data={}
    for g,r,j,k,m,t in rows:
        verify_timing(t)
        if t[2]>=t[1]:
            raise ValueError("native timing")
        data[g,r,j,k,m]=t
    return data


def compare(body,rev):
    jobs=[]
    matches=[]
    for g in groups(rev):
        n,ks=depths(g)
        count=4*n*len(ks)
        jobs.extend([(str(count),)*3+(str(count*8),)]*2)
        matches.append((g,str(n*len(ks)*3)))
    if (re.findall(r"jobs=(\d+) submissions=(\d+) waits=(\d+) branches=(\d+) backup=0",body)!=jobs or
        re.findall(r"^matched (\w+) (\d+)$",body,re.M)!=matches or
        "PASS 180 matched panel calls" not in body):
        raise ValueError("worker counts")
    data=audit([json.loads(s[6:]) for s in body.splitlines() if s.startswith("trial ")],rev)
    print("ms panel E406 backend, panel minus each, wins and paired ratios")
    for g in groups(0):
        n,ks=depths(g)
        def col(k,m,index=0):
            return [data[g,r,j,k,m][index] for r in range(3) for j in range(n)]
        def show(label,cols):
            d=[differences(cols[0],z) for z in cols[1:]]
            print(g,label,"n",len(cols[0]),*map(med,cols),"delta",*map(med,d),
                  "wins",*(sum(x<0 for x in v) for v in d),
                  "ratio",*(med(x/y for x,y in zip(cols[0],z)) for z in cols[1:]))
        for k in ks:
            show(k,[col(k,m) for m in ENGINES])
        if len(ks)==2:
            def cost(m,index=0):
                return [t/(ks[1]-1) for t in differences(col(ks[1],m,index),col(1,m,index))]
            show("extra",[cost(m) for m in ENGINES])
            print(g,"incremental GPU saved",med(differences(cost("branch_pick",2),cost("panel",2))),
                  "E406 minus peer",med(differences(cost("branch_pick"),cost("backend"))))


def replay(path):
    raw=read(path)
    rev,=map(int,re.findall(r"\breverse[ =]([01])$",raw,re.M))
    if "ready True" not in raw:
        raise ValueError("control")
    stamp,=re.findall(r"^proof (.+)$",raw,re.M)
    print(raw.splitlines()[1],"proof",stamp,"reverse",rev)
    if "BEGIN panel" in raw:
        compare(raw.split("BEGIN panel")[1],rev)
    else:
        diagnostic(raw,rev)
    print("PASS panel review")
    return stamp,rev


if __name__=="__main__":
    if len(sys.argv)!=5:
        raise ValueError("two probe and two comparison traces")
    for i in (1,3):
        (a,x),(b,y)=map(replay,sys.argv[i:i+2])
        if a!=b or (x,y)!=(0,1):
            raise ValueError("proof or order")
