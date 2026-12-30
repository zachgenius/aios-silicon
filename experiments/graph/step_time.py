"""Estimate marginal feedback latency after identical prompt paths."""
import os
from pathlib import Path
from statistics import median
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from sequence_bench import panel,build,MODEL,digest,check,cases,serve,sample,show


def verify():
    check(sys.flags.no_site and sys.flags.isolated,"isolated client")
    check(digest(MODEL)=="fa49d3e10c862b249af8daed62cf22e5772b1e4f8ccd0dfeaaf70051563254b8","GGUF drift")
    build()


def compare(keys,rounds=8):
    rows=cases()
    del rows["held"],rows[64,1]
    print("engines",keys,"load",os.getloadavg())
    records=panel(keys,rows,rounds)
    for n,k in ((6,59),(32,33)):
        steps={}
        for key in keys:
            times=[(a[key][0]-b[key][0])/(k-1) for a,b in
                   zip(records[n,k],records[n,1],strict=True)]
            check(min(times)>0,"negative step")
            steps[key]=times
            print("feedback",n,k,key,"median ms",median(times),"tok/s",1000/median(times),
                  "range",min(times),max(times))
        for key in keys[1:-1]:
            for ref in (keys[0],keys[-1]):
                ratios=[a/b for a,b in zip(steps[key],steps[ref],strict=True)]
                print("paired",n,k,key,"/",ref,median(ratios),"wins",
                      sum(r<1 for r in ratios),"of",len(ratios),"range",min(ratios),max(ratios))
    print("load",os.getloadavg())
    print("PASS matched one-submission requests and greedy IDs")


def mixed(keys):
    held=cases()["held"]
    check(len(held)==8 and all(7<=len(ids)<=32 and len(gold)==33 for _,ids,gold in held),"held panel")
    print("held engines",keys,"load",os.getloadavg())
    trials=[]
    with serve(keys,"sequence_hits=33,0",33*32) as workers:
        sample(workers,held[0],0)
        for r in range(4):
            for i in (range(8) if r%2==0 else reversed(range(8))):
                row=held[i]
                result=sample(workers,row,i+r)
                show("held"+str(r),row,result)
                trials.append(result)
    for key in keys:
        print("held",key,"median client ms",median(t[key][0] for t in trials))
        for ref in (keys[0],keys[-1]):
            ratios=[t[key][0]/t[ref][0] for t in trials]
            print("held paired",key,"/",ref,median(ratios),"wins",sum(r<1 for r in ratios))
    print("load",os.getloadavg())
    print("PASS held IDs and all warmups")


if __name__=="__main__":
    verify()
    compare(("parallel","column","merged","default"))
