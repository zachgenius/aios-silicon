"""E151 offline review. Check order, token agreement, submission counts and rates."""
from collections import Counter
from pathlib import Path
from statistics import median
from math import isclose
import ast


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def review(file,expected):
    lines=Path("results/2026-12-24-isa-causal-"+file+".txt").read_text().splitlines()
    require("Clean working tree" in lines and lines[-1]=="Suite exit=0","trace")
    require(any("offloaded 29/29" in line for line in lines),"offload")
    hashes={line.split()[1]:line.split()[2] for line in lines if line.startswith("binary ")}
    names={"compiler","native","e125","group4","group16","llama"}
    require(hashes.keys()==names and len({hashes[k] for k in names-{"e125","llama"}})==1,"binary set")
    indexes=[i for i,line in enumerate(lines) if line.startswith("panel ")]
    for start,(n,k) in zip(indexes,expected,strict=True):
        require(list(map(int,lines[start].split()[1:3]))==[n,k],"workload")
        ids=ast.literal_eval(lines[start+1].removeprefix("reference "))
        require(len(ids)==k and ids[:4]==[21718,13,576,6722],"IDs")
        rows={key:[] for key in names}
        positions=Counter()
        edges=Counter()
        for j in range(-1,6):
            order=[]
            for rank in range(6):
                tag,size,count,rep,key,submits,a,b,p,d,match,agreement=lines[start+2+(j+1)*6+rank].split()
                require(tag=="trial" and list(map(int,(size,count,rep)))==[n,k,j],"panel")
                require(match=="matched" and int(agreement)==k,"output mismatch "+key)
                group={"group4":4,"group16":16}.get(key,1)
                chunks={5:5,4096:16}[n]
                require(int(submits)==(0 if key=="llama" else 1+(chunks+group-1)//group),"submits")
                first,total,rate,decode=map(float,(a,b,p,d))
                require(0<first<total and isclose(rate,n*1000/first) and
                        isclose(decode,(k-1)*1000/(total-first)),"rate")
                if j>=0:
                    positions[key,rank]+=1
                    rows[key].append((first,total,rate,decode))
                order.append(key)
            require(set(order)==names,"engine order")
            if j>=0:
                edges.update(zip(order,order[1:]))
        require(len(positions)==36 and len(edges)==30 and max([*positions.values(),*edges.values()])==1,"balance")
        for line in lines[start+44:start+50]:
            fields=line.split()
            calculated=list(map(median,zip(*rows[fields[3]],strict=True)))
            require(fields[0]=="median" and all(isclose(a,float(b)) for a,b in
                    zip(calculated,fields[8:],strict=True)),"medians")
            print(n,k,fields[3],"medians",*(round(x,3) for x in calculated))
        for line in lines[start+50:start+56]:
            fields=line.split()
            a,b=fields[3:5]
            ratios=[x[1]/y[1] for x,y in zip(rows[a],rows[b],strict=True)]
            require(fields[0]=="paired" and isclose(median(ratios),float(fields[6])) and
                    sum(r>1 for r in ratios)==int(fields[8]),"paired ratio")
        for key in ("native","group16"):
            gaps=[x[1]-y[1] for x,y in zip(rows[key],rows["llama"],strict=True)]
            pre=[x[0]-y[0] for x,y in zip(rows[key],rows["llama"],strict=True)]
            print(n,k,key,"median paired gaps vs llama ms, total / prefill / decode",
                  *(round(median(v),3) for v in (gaps,pre,[g-p for g,p in zip(gaps,pre)])))
    return hashes,next(line for line in lines if line.startswith("Source "))


if __name__=="__main__":
    require(review("bench",[(5,12),(4096,12)])==review("long",[(4096,64)]),"revision drift")
    print("PASS 108 measured runs, 18 warmups, six balanced orders per panel and all generated token comparisons")
