"""Recompute reported intervals and match output hashes to the forward checks."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import math


def require(ok,why):
    if not ok:
        raise ValueError(why)


def read(suffix):
    rows=Path("results/2026-12-24-"+suffix+".txt").read_text().splitlines()
    require("Clean working tree" in rows and rows[-1]=="Suite exit=0" and
            any(row.startswith("Source ") for row in rows),suffix)
    return rows


def review(rows,models,keys,rounds,references):
    order=defaultdict(list)
    raw=defaultdict(list)
    summary={}
    signatures=[]
    for row in rows:
        f=row.split()
        if row.startswith("trial "):
            _,name,j,key,*t=f
            x=tuple(map(float,t))
            require(len(x)==3 and all(math.isfinite(v) and v>0 for v in x),"timer")
            require(int(j)==len(raw[name,key]),"round")
            raw[name,key].append(x)
            order[name,int(j)].append(key)
        if row.startswith("median engine gpu client ms "):
            tag=f[5],f[6]
            require(tag not in summary,"duplicate")
            summary[tag]=f[7:]
        if row.startswith("oracle "):
            signatures.append(f[-1])
    require(set(raw)==set(summary)=={(model,key) for model in models for key in keys},"coverage")
    require(len(signatures)==len(raw) and all(h in references for h in signatures),"unverified outputs")
    require(sum(s.startswith("PASS all timed") for s in rows)==len(models),"missing timing gate")
    for name in models:
        for j in range(0,rounds,2):
            seq=order[name,j]
            require(sorted(seq)==sorted(keys) and seq==order[name,j+1][::-1],"order")
        base=raw[name,"indexed"]
        for key in keys:
            data=raw[name,key]
            require(len(data)==rounds,"samples")
            spec=summary[name,key]
            for i,field in enumerate(("engine","gpu","client")):
                med=median(x[i] for x in data)
                ratio=median(x[i]/y[i] for x,y in zip(base,data))
                wins=sum(x[i]>y[i] for x,y in zip(base,data))
                require(abs(float(spec[i])-med)<.000006 and abs(float(spec[i+5])-ratio)<.0001 and
                        int(spec[i+9])==wins and int(spec[-1])==rounds,field)
            savings=median(x[0]-y[0] for x,y in zip(base,data))
            print(name,key,"paired engine savings ms",round(savings,5),"wins",spec[9],"of",rounds)


def main():
    require(any(s.startswith("PASS matrix orientation") for s in read("e273-contract")),"contract")
    models=("encoder","image","decoder")
    forward=read("e274-forward")+read("e275-bf16")
    holdout=read("e279-confirm")
    def refs(rows):
        outputs=[s.split() for s in rows if s.startswith("gpu values ")]
        require(all(0<=float(s[6])<1e-4 for s in outputs),"source error")
        return [s[-1] for s in outputs]
    require(len(refs(forward))==len(refs(holdout))==6,"source coverage")
    options=("indexed","dense")
    for suffix,more in [("e276-time",()),("e277-bias",("bias",)),("e278-tiles",("tile8","tile16"))]:
        rows=read(suffix)
        review(rows,models[:2] if more else models,options+more,18,refs(forward)+refs(rows))
    require(refs(holdout)==[s.split()[-1] for s in holdout if s.startswith("oracle ")],"holdout order")
    require([s.split()[2] for s in holdout if s.startswith("holdout fixture ")]==
            [s.split()[1] for s in holdout if s.startswith("fixture ")],"holdout inputs")
    review(holdout,models,options,12,refs(holdout))
    print("PASS archived forward hashes, timing coverage, reversed orders, medians, paired ratios and wins")


if __name__=="__main__":main()
