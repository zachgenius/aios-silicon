"""Review the joint 256-row control and the separate AIOS crossover."""
from collections import Counter
import json
from math import isfinite
from statistics import median
from review_matrix import trace,check


def one(rows,prefix):
    line,=[x[len(prefix):] for x in rows if x.startswith(prefix)]
    return line


def main():
    rows=trace("gap-equal")
    old=trace("gap-time")
    check(one(rows,"request 4096 64 ")==one(old,"request 4096 64 "),"prompt")
    check(one(rows,"BF16 ").split(" external ")[0]==one(old,"BF16 ").split(" external ")[0],"controls")
    names=["aios","batch256","plain16","plain32"]
    for key in names:
        check(one(rows,"tokens 4096 "+key+" ")==one(old,"tokens 4096 aios "),"history")
        if key!="aios":
            fmt="f32" if key=="plain32" else "f16"
            expected=f"{key} 29/29 {fmt} 256 observer False FA kernels {key=='batch256'} cast kernel False"
            check(expected in rows,"placement or variant")
    trials=[line.split() for line in rows if line.startswith("trial ")]
    check(len(trials)==36,"count")
    values={k:[] for k in names}
    pos=Counter()
    edges=Counter()
    for j in range(-1,8):
        order=[]
        for tag,rep,n,key,a,b,c,g,h in trials[(j+1)*4:(j+2)*4]:
            a,b,c=map(float,(a,b,c))
            check(int(rep)==j and n=="4096" and 0<a<b<=c+.05 and isfinite(c),"timing")
            if j>=0:
                values[key].append((a,b-a,b,c,63000/(b-a)))
            order.append(key)
        check(set(order)==set(names),"order")
        if j>=0:
            pos.update(enumerate(order))
            edges.update(zip(order,order[1:]))
    check(len(pos)==16 and len(edges)==12 and set(pos.values())==set(edges.values())=={2},"balance")
    for key,v in values.items():
        print(key,"first, decode, total, client ms, decode t/s",*(round(median(x),3) for x in zip(*v)))
    for a,b in (("aios","batch256"),("aios","plain32"),("aios","plain16"),
                ("plain32","plain16"),("plain16","batch256")):
        pairs=list(zip(values[a],values[b],strict=True))
        diff=[[x[i]-y[i] for x,y in pairs] for i in range(4)]
        print(a,"minus",b,"ms",*(round(median(x),3) for x in diff),
              "positive counts",*(sum(x>0 for x in d) for d in diff))
    short=trace("gap-crossover")
    for n in (256,512):
        check(len(json.loads(one(short,f"{n} IDs ")))==64,"ID count")
        raw=[s.split() for s in short if s.startswith(f"{n} ") and "decode wall/gpu" in s]
        check(len(raw)==14,"pairs")
        ratios=[]
        for j in range(-1,6):
            expected=["window","early"][::1 if j%2==0 else -1]
            times={}
            for name,r in zip(expected,raw[(j+1)*2:(j+2)*2],strict=True):
                check(r[2]==name and int(r[1])==j and 0<float(r[-1])<=float(r[-2]),"timers")
                times[name]=float(r[-2])
            if j>=0:ratios.append(times["window"]/times["early"])
        print(n,"paired ratio",median(ratios),"wins",sum(r>1 for r in ratios))
    print("PASS equal-batch controls, 32 timed + 4 warm and 12 crossover pairs")


if __name__=="__main__":
    main()
