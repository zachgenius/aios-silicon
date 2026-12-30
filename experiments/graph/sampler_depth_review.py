"""E407. Audit the depth pairs separately from the short four-way comparison."""
from pathlib import Path
import json
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from sampler_order import deep_order
from branch_pick_review import med,verify_timing,widths,read


def audit(rows,rev):
    if [tuple(x[:5]) for x in rows]!=[(b,*s) for b in widths(rev) for s in deep_order(b,rev)]:
        raise ValueError("depth order")
    data={}
    for b,r,j,k,m,t in rows:
        verify_timing(t)
        if not t[2]<t[1]:
            raise ValueError("GPU or prefix timing")
        data[b,r,j,k,m]=t[0]
    return data


def replay(path):
    raw=read(path)
    proof,=re.findall(r"^proof ([a-f0-9]{64})$",raw,re.M)
    reverse,=re.findall(r"^reverse ([01])$",raw,re.M)
    rev=int(reverse)
    if "ready True" not in raw:
        raise ValueError("readiness")
    body=raw.split("BEGIN depth pairs\n")[1]
    if (re.findall(r"jobs=(\d+) submissions=(\d+) waits=(\d+) branches=(\d+) backup=0",body)!=
        [("40",)*3+(str(40*b),) for b in widths(rev)] or "PASS 128 depth calls" not in body):
        raise ValueError("coverage")
    inputs={}
    for b,s in re.findall(r"^inputs ([48]) (.*)$",body,re.M):
        b=int(b)
        rows=json.loads(s)
        if (len(rows)!=4 or b in inputs or len({tuple(x) for x,_,_ in rows})!=4 or
            any(w!=b or len(x)!=b or len(x)+w*k!=64 for x,w,k in rows)):
            raise ValueError("position limit")
        inputs[b]=rows
    if list(inputs)!=list(widths(rev)):
        raise ValueError("missing inputs")
    data=audit([json.loads(s[6:]) for s in body.splitlines() if s.startswith("trial ")],rev)
    print(raw.splitlines()[1],"proof",proof,"reverse",rev)
    for b in (4,8):
        limit=64//b-1
        def col(k,m):
            return [data[b,r,j,k,m] for j in range(4) for r in range(4)]
        for k in (1,limit):
            x,y=col(k,"aios"),col(k,"backend")
            print("roots",b,"steps",k,"n",len(x),"client ms",med(x),med(y),
                  "paired delta",med(a-z for a,z in zip(x,y)),
                  "ratio",med(a/z for a,z in zip(x,y)),"wins",sum(a<z for a,z in zip(x,y)))
        def incremental(m):
            return [(a-z)/(limit-1) for a,z in zip(col(limit,m),col(1,m),strict=True)]
        ai,peer=incremental("aios"),incremental("backend")
        delta=[x-y for x,y in zip(ai,peer,strict=True)]
        print(b,"incremental ms",med(ai),med(peer),"paired AIOS minus backend",med(delta),
              "slower",sum(x>0 for x in delta),"of",len(delta))
    print("PASS depth comparison")
    return proof,inputs,rev


if __name__=="__main__":
    (a,x,i),(b,y,j)=map(replay,sys.argv[1:])
    if a!=b or x!=y or (i,j)!=(0,1):
        raise ValueError("depth drift")
