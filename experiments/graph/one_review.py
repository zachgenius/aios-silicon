"""E409 offline replay of warm pairs, process launches and layout probes."""
from pathlib import Path
from math import isfinite
import json
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from branch_pick_review import read,med,verify_timing
from one_order import MODES,SHAPES,widths,schedule


def paired(one,control):
    d=[a-b for a,b in zip(one,control,strict=True)]
    return [med(one),med(control),med(d),med(x/y for x,y in zip(one,control)),sum(x<0 for x in d)]


def audit(rows,rev):
    if [tuple(row[:6]) for row in rows]!=[(b,*s) for b in widths(rev) for s in schedule(b,rev)]:
        raise ValueError("order")
    table={}
    for b,r,j,n,k,m,t in rows:
        verify_timing(t)
        if t[2]>=t[1]:
            raise ValueError("timing")
        table[b,r,j,n,k,m]=t
    return table


def warm(raw,rev):
    body=raw.split("BEGIN one\n")[1]
    jobs=[]
    for b in widths(rev):
        count=len(SHAPES[b])*10
        jobs.extend([(str(count),)*3+(str(b*count),)]*2)
    if (re.findall(r"jobs=(\d+) submissions=(\d+) waits=(\d+) branches=(\d+) backup=0",body)!=jobs
        or "PASS 160 paired calls" not in body):
        raise ValueError("accounting")
    rows=[json.loads(s[7:]) for s in body.splitlines() if s.startswith("sample ")]
    data=audit(rows,rev)
    print("width input steps one panel delta ratio wins/8")
    for b in (4,8):
        def cols(n,k):
            return [[data[b,r,j,n,k,m][0] for j in range(2) for r in range(4)] for m in MODES]
        for n,k in SHAPES[b]:
            print("client",b,n,k,*paired(*cols(n,k)))
        k=64//b-1
        print("incremental",b,*paired(*[[(x-y)/(k-1) for x,y in zip(a,c)]
                                        for a,c in zip(cols(b,k),cols(b,1))]))
    return sorted(re.findall(r"^inputs ([48]) (.*)$",body,re.M))


def startup(raw):
    print(*re.findall(r"^artifact .+$",raw,re.M),sep="\n")
    rows=[s.split()[1:] for s in raw.splitlines() if s.startswith("launch ")]
    if ([(int(r),m) for r,m,*_ in rows]!=[(i,m) for i in range(4)
        for m in (MODES[::-1] if i%2 else MODES)] or "PASS eight fresh processes" not in raw):
        raise ValueError("launch order")
    times={m:[] for m in MODES}
    for _,m,wall,request,rss,foot in rows:
        v=[float(wall),float(request),int(rss),int(foot)]
        if not all(isfinite(x) and x>0 for x in v) or v[0]<=v[1]:
            raise ValueError("startup measurement")
        times[m].append(v)
    for j,label in enumerate(("first_ms","native_ms","rss","footprint")):
        print(label,*paired(*[[v[j] for v in times[m]] for m in MODES]))


def blocks(raw):
    for b in (4,8):
        part=raw.split(f"width {b}\n")[1].split("PASS matched internal projections")[0]
        if f"verified {b*399936} floats per variant" not in part:
            raise ValueError("block output coverage")
        times=[[] for _ in range(4)]
        rows=[s.split()[1:] for s in part.splitlines() if s.startswith("sample ")]
        if len(rows)!=96:
            raise ValueError("block count")
        for i,(r,m,t) in enumerate(rows):
            q,s=divmod(i,4)
            if (int(r)!=q or int(m)!=(q+(3-s if q//4%2 else s))%4 or
                not isfinite(float(t)) or float(t)<=0):
                raise ValueError("block order")
            times[int(m)].append(float(t))
        print("projection ms",b,"control 8 32 128",*map(med,times))


def replay(path):
    raw=read(path)
    if "ready True" not in raw:
        raise ValueError("unstable")
    print(raw.splitlines()[1])
    if "PASS matched internal projections" in raw:
        blocks(raw)
        return
    proof,=re.findall(r"^proof (.+)$",raw,re.M)
    if "BEGIN one" in raw:
        rev,=map(int,re.findall(r"^reverse ([01])$",raw,re.M))
        return proof,rev,warm(raw,rev)
    startup(raw)
    return proof


if __name__=="__main__":
    (a,i,x),(b,j,y),p=map(replay,sys.argv[1:4])
    if not a==b==p or (i,j)!=(0,1) or x!=y:
        raise ValueError("session drift")
    for f in sys.argv[4:]:
        replay(f)
    print("PASS one-copy audit")
