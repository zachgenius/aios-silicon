"""E394 paired client and GPU timing review. Requires no model files."""
from pathlib import Path
from math import isfinite
from statistics import median
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from held_review import check,state,times
from phase_stats import KEYS,order,panel

SIZES=(7,8,9,15,16,17)
NAMES=("java","logic")
GOLD="7c62702644168944b29b5d554f133d24ef2970cdd0b75bfc4e02d2c16ed7e42d"


def validate(rows,launches=order):
    check([(x["round"],x["mode"]) for x in rows]==
          [(r,m) for r in range(6) for m in launches(r)],"launch order")
    result={}
    for x in rows:
        r,m=x["round"],x["mode"]
        sizes=[(r+j)%6 for j in (0,1,-1,2,-2,3)]
        expected=[[k,j+6*s] for k in ((33,1) if r%2 else (1,33))
                  for j in sizes for s in (r%2,1-r%2)]
        check(x["jobs"]==expected and len(x["times"])==24,"matched prefix order")
        state(x["before"])
        state(x["after"])
        for (k,i),t in zip(expected,x["times"],strict=True):
            times(t[:3])
            if m in ("sample","old"):
                check(len(t)==7 and all(isfinite(v) for v in t),"counter count")
                gpu,first,gap,tail,outside=t[2:]
                check(first>0 and gap>=0 and outside>=-.002*gpu-1e-6
                      and abs(gpu-first-gap-tail-outside)<.000005
                      and (tail>0 if k==33 else gap==tail==0),"phase span")
            else:
                check(len(t)==3 and (m!="llama" or k==1 or t[1]>t[2]),"client timing")
            result.setdefault((r,i//6,SIZES[i%6],k),{})[m]=t
    return result


def report(rows):
    data=validate(rows)
    trials=[(r,NAMES[p],n,k,v) for (r,p,n,k),v in data.items() if k==33]
    panel("prefixes",trials)
    def metrics(r,p,n):
        one=data[r,p,n,1]
        v=data[r,p,n,33]
        llama=v["llama"]
        return (one["base"][0],one["llama"][0],v["sample"][3],llama[2],v["sample"][5],
                llama[1]-llama[2],v["base"][0],llama[0])
    print("ms: single client, first in 33, remaining 32, full client. AIOS then llama.cpp")
    for n in SIZES:
        samples=[metrics(r,p,n) for r in range(6) for p in range(2)]
        print(n,*[round(median(v),4) for v in zip(*samples,strict=True)])
    for a,b in ((7,8),(8,9),(15,16),(16,17)):
        d=[[y-x for x,y in zip(metrics(r,p,a),metrics(r,p,b),strict=True)]
           for r in range(6) for p in range(2)]
        print(a,b,"paired step",*[round(median(v),4) for v in zip(*d,strict=True)])
        for j in range(4):
            v=[t[j] for t in d]
            print("column",j,"positive",sum(t>0 for t in v),"of",len(v),
                  "round means",*[round((x+y)/2,3) for x,y in zip(v[::2],v[1::2])])
    print("pressure",sorted({x[k]["pressure"] for x in rows for k in ("before","after")}),
          "swapouts",rows[-1]["after"]["swapouts"]-rows[0]["before"]["swapouts"])


def load(path,launches=order):
    lines=Path(path).read_text().splitlines()
    check("Clean working tree" in lines and lines[-1]=="Suite exit=0","trace header")
    check("prefix panel "+GOLD in lines and
          "PASS all lengths, direct 1 and 33 outputs, IDs, routes and single submissions" in lines,
          "reference and live checks")
    check([s for s in lines if s.startswith("checked ")]==
          [f"checked 0 {m} requests 25 IDs 409" for r in range(6) for m in launches(r)],
          "worker counts")
    return [json.loads(s.removeprefix("prefix_block ")) for s in lines if s.startswith("prefix_block ")]


if __name__=="__main__":
    check(len(sys.argv)>1,"supply trace paths")
    for path in sys.argv[1:]:report(load(path))
