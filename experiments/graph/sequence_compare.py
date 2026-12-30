"""Validate the latency curve at previously uncompiled prompt lengths."""
import sys
from pathlib import Path
from statistics import median
import os

sys.path.insert(0,str(Path(__file__).resolve().parent))
from sequence_bench import panel,build,MODEL,digest,check,cases,serve,sample,show
from sequence_paths import LIVE
from hybrid_validate import references


def main():
    check(sys.flags.no_site and sys.flags.isolated,"use isolated Python")
    check(digest(MODEL)=="fa49d3e10c862b249af8daed62cf22e5772b1e4f8ccd0dfeaaf70051563254b8","export drift")
    build()
    keys=("compact",*LIVE,"default")
    seqs=references()
    rows={(n,1):[(f"E336-{i}",s[:n],s[n:n+1]) for i,s in enumerate(seqs)]
          for n in (7,16,31,32,33,61,64)}
    print("load",os.getloadavg())
    records=panel(keys,rows)
    for s,trials in records.items():
        ratio=[x["parallel"][0]/x["default"][0] for x in trials]
        saved=[x["flex"][0]-x["parallel"][0] for x in trials]
        print(s,"paired parallel / llama",median(ratio),"ms saved by SIMD",median(saved),
              "range",min(saved),max(saved))
    rows=cases()
    held=rows.pop("held")
    del rows[64,1]
    records=panel(keys,rows)
    for n,k in ((6,59),(32,33)):
        for key in keys:
            ms=[(x[key][0]-y[key][0])/(k-1) for x,y in
                zip(records[n,k],records[n,1],strict=True)]
            check(min(ms)>0,"feedback estimate")
            print("feedback",n,k,key,"median ms",median(ms),"tok/s",1000/median(ms))
    check(all(7<=len(ids)<=32 for _,ids,_ in held),"held geometry")
    trials=[]
    with serve(keys,"sequence_hits=33,0") as workers:
        sample(workers,held[0],0)
        for r in range(4):
            for i in (range(8) if r%2==0 else reversed(range(8))):
                row=held[i]
                result=sample(workers,row,i+r)
                show("held"+str(r),row,result)
                trials.append(result)
    for k in keys:
        print("held",k,"median",median(x[k][0] for x in trials),"paired speed vs compact",
              median(x["compact"][0]/x[k][0] for x in trials),
              "wins",sum(x["compact"][0]>x[k][0] for x in trials),"of",len(trials))
    print("load",os.getloadavg())
    print("PASS variable lengths, all warmups, prompt, feedback and held IDs exact")


if __name__=="__main__":
    main()
