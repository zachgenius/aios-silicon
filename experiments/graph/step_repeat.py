"""Split the long request into two equal increments to check first-token subtraction."""
from pathlib import Path
from statistics import median
import os
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from step_time import verify,panel,cases,check


def main():
    verify()
    keys=("parallel","ordered","chain","default")
    base=cases()
    rows={}
    for n,k in ((6,59),(32,33)):
        for length in (1,(1+k)//2,k):
            rows[n,length]=[(name,ids,gold[:length]) for name,ids,gold in base[n,k]]
    print("engines",keys,"load",os.getloadavg())
    data=panel(keys,rows,rounds=8)
    for n,k in ((6,59),(32,33)):
        mid=(k+1)//2
        for start,end in ((1,mid),(mid,k),(1,k)):
            costs={}
            for key in keys:
                ms=[(a[key][0]-b[key][0])/(end-start) for a,b in
                    zip(data[n,end],data[n,start],strict=True)]
                check(min(ms)>0,"negative incremental time")
                costs[key]=ms
                print("increment",n,start,end,key,"median ms",median(ms),
                      "tok/s",1000/median(ms),"range",min(ms),max(ms))
            for ref in ("parallel","ordered","default"):
                ratios=[a/b for a,b in zip(costs["chain"],costs[ref],strict=True)]
                print("paired",n,start,end,"chain /",ref,median(ratios),
                      "wins",sum(x<1 for x in ratios),"of",len(ratios))
    print("load",os.getloadavg())
    print("PASS intermediate lengths and all output IDs")


if __name__=="__main__":
    main()
