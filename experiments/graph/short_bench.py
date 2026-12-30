"""Keep first and full requests adjacent for each resident worker."""
from pathlib import Path
from statistics import median
import os
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from hybrid_replay import run
from hybrid_validate import DISABLED,references
from sequence_bench import serve,ask,check,cases,show
from step_time import verify
from sequence_paths import short_hits


def issue(workers,key,row):
    label="default" if key=="default" else "compact"
    out,times=ask({label:workers[key]},label,row)
    check(out==row[2],"timed greedy ID "+key+" "+row[0])
    return times


def schedule(keys,rows,rounds,paired):
    issued=[rows[0]]+[row for _ in range(rounds) for row in rows]
    copies=2 if paired else 1
    check(len(issued)*copies<=64 and rounds%len(keys)==0,"trial budget or rotation")
    counts=[copies*sum(lo<=len(ids)<=hi for _,ids,_ in issued) for lo,hi in ((7,32),(33,64))]
    feedback=sum(len(gold)-1 for _,_,gold in issued)
    short=short_hits([len(ids) for _,ids,_ in issued]*copies)
    return f"sequence_hits={counts[0]},{counts[1]}",feedback,short


def trials(keys,rows,rounds,paired,orders=None):
    expected,feedback,short=schedule(keys,rows,rounds,paired)
    results=[]
    print("panel",keys,"paired",paired,"rows",len(rows),"rounds",rounds,"load",os.getloadavg())
    with serve(keys,expected,feedback,short) as workers:
        for r in range(-1,rounds):
            items=[0] if r<0 else list(range(len(rows)))
            if r%2:
                items.reverse()
            for j in items:
                name,ids,gold=rows[j]
                short=(name,ids,gold[:1])
                subset=[short,rows[j]] if paired else [short]
                offset=j+r
                if orders is None:
                    shift=offset%len(keys)
                    order,reverse=keys[shift:]+keys[:shift],offset%2
                else:
                    order,reverse=orders[offset%len(orders)]
                    check(sorted(order)==sorted(keys),"worker permutation")
                if reverse:
                    subset.reverse()
                samples={len(row[2]):{} for row in subset}
                for key in order:
                    for row in subset:
                        samples[len(row[2])][key]=issue(workers,key,row)
                if r>=0:
                    for row in subset:
                        show(r,row,samples[len(row[2])])
                    results.append((name,len(ids),samples))
    print("load",os.getloadavg())
    return results


def report(records,keys,group):
    summaries={}
    control="chain" if "chain" in keys else keys[0]
    for name,n,samples in records:
        summaries.setdefault(group(n),[]).append(samples)
    for label,rows in summaries.items():
        for length in sorted(rows[0]):
            for key in keys:
                times=[r[length][key][0] for r in rows]
                print("summary",label,length,key,len(times),"ms",median(times),"range",min(times),max(times))
                if key=="default":
                    continue
                for ref in (("default",) if key==control else (control,"default")):
                    ratios=[x/r[length][ref][0] for x,r in zip(times,rows,strict=True)]
                    print("ratio",label,length,key,ref,median(ratios),"wins",sum(x<1 for x in ratios))
        if len(rows[0])==2:
            k=max(rows[0])
            for key in keys:
                if key=="default":continue
                first=[r[1][key][0]-r[1]["default"][0] for r in rows]
                full=[r[k][key][0]-r[k]["default"][0] for r in rows]
                tail=[b-a for a,b in zip(first,full,strict=True)]
                print("gap",label,key,"vs llama first",median(first),"tail",median(tail),
                      "total",median(full),"total wins",sum(x<0 for x in full))


def paired_requests(keys):
    panel=cases()
    select=[(name,ids,gold[:33]) for n in (6,32) for name,ids,gold in panel[n,65-n]]
    # Every worker sees each pair in every order slot for each prompt.
    report(trials(keys,select,len(keys)*(2 if len(keys)==3 else 1),True),keys,lambda n:n)
    held=panel["held"]
    gathered=[]
    for sub in (held[:4],held[4:]) if len(keys)==4 else (held,):
        gathered.extend(trials(keys,sub,len(keys),True))
    report(gathered,keys,lambda n:"held")


def boundary(keys,lengths,rounds):
    seqs=references()
    inputs=[seqs[j%2][:n] for j,n in enumerate(lengths)]
    first=run([(ids,1,64,DISABLED) for ids in inputs])
    rows=[("prefix-"+str(j%2),ids,out) for j,(ids,(out,_,_)) in enumerate(zip(inputs,first,strict=True))]
    report(trials(keys,rows,rounds,False),keys,lambda n:n)


if __name__=="__main__":
    verify()
    keys=("parallel","chain","default")
    boundary(keys,range(1,11),6)
    paired_requests(keys)
    print("PASS first output, full continuation and all warmups")
