"""E287. Recompute resident timings from the committed E281–286 traces."""
from collections import Counter,defaultdict
from statistics import median
import math
from review_dense import read,require


def audit(rows,layout,n,keys,*,pick="dense"):
    groups=defaultdict(list)
    order=defaultdict(list)
    for line in rows:
        f=line.split()
        if f[:2]!=[layout,str(n)]:continue
        j=int(f[2])
        if j<0:continue
        mode=f[3]
        order[j].append(mode)
        if layout=="trial":
            first,decode,wall,gpu=map(float,f[4:])
            require(0<first<=first+decode<=wall+.2 and gpu>=0,"phases")
            groups[mode].append([first,decode,wall])
        else:
            num=int(f[4])
            require(num==dict(generate=n//256+1,stage=2,chain=1)[mode],"submissions")
            wall,total,gpu=map(float,f[5:])
            require(0<gpu<=total+.2<=wall+.4,"worker timing")
            groups[mode].append([wall,total,gpu])
        require(j==len(groups[mode])-1 and all(math.isfinite(t) for t in groups[mode][-1]),"trial")
    require(list(order)==list(range(6)) and all(sorted(x)==sorted(keys) for x in order.values()),"coverage")
    require(all(order[j]==order[j+1][::-1] for j in (0,2,4)),"order")
    for mode in keys:
        times=groups[mode]
        a,b,c=map(median,zip(*times))
        if layout=="trial":
            line,=[s.split() for s in rows if s.startswith(f"summary {n} {mode} ")]
            require(line[3:5]==["match","32"],"history")
            require(all(abs(x-float(y))<=.00051 for x,y in zip((a,b,c),line[10:13],strict=True)) and
                    abs(31000/b-float(line[15]))<=.0051,"summary")
            print(n,mode,"first decode wall t/s",*[round(t,3) for t in (a,b,c,31000/b)])
        else:
            line,=[s.split() for s in rows if s.startswith(f"median wall worker GPU {layout} {n} {mode} ")]
            require(all(abs(x-float(y))<=.00101 for x,y in zip((a,b,c),line[-3:],strict=True)),"medians")
            print(n,layout,mode,"wall worker GPU",*[round(t,3) for t in (a,b,c)])
    pick,idx=(pick,2) if layout=="trial" else ("chain",0)
    for mode in keys:
        if mode==pick:continue
        pairs=[(x[idx],y[idx]) for x,y in zip(groups[mode],groups[pick],strict=True)]
        print(n,layout,pick,"vs",mode,"wall ratio",round(median(y/x for x,y in pairs),4),
              "saved ms",round(median(x-y for x,y in pairs),3),"wins",sum(y<x for x,y in pairs))


def main():
    replay,link,cache,base,gate,chain=map(read,("e281-replay","e282-link","e283-cache","e284-time",
                                               "e285-chain","e286-time"))
    require(any(s.startswith("PASS 28 score rows") for s in replay),"source")
    require(any(s.startswith("captured dense calls 196 pipelines 5") for s in link),"lowering")
    require([s.split()[1] for s in cache if " rows " in s and s.startswith("PASS ")]==["108","64"],"scores")
    digests=Counter(s.split()[7] for s in cache if "active KV records" in s)
    require(sorted(digests.values())==[4,4],"cache states")
    sizes={s.split()[0]:list(map(int,s.split()[-2:])) for s in cache if "cache 4159 " in s}
    require(sizes["control"][1]==sizes["dense"][1],"cache size")
    print("buffer saving MiB",(sizes["control"][0]-sizes["dense"][0])/2**20)
    require(list(Counter(s.split()[-1] for s in gate if "IDs and terminal KV" in s).values())==[7],"chain")
    fixtures={s for s in base if s.startswith("fixture ")}
    require(len(fixtures)==3 and Counter(s for s in chain if s.startswith("fixture "))==
            Counter({s:2 for s in fixtures if s.split()[1]!="64"}),"inputs")
    require(sorted(Counter(s for s in chain if s.startswith("history ")).values())==[2,2],"histories")
    for n in (4096,512,64):
        audit(base,"trial",n,("selected","dense","packed","llama","llama32"))
    for layout in ("packed","dense"):
        for n in (4096,512):
            audit(chain,layout,n,("generate","stage","chain"))
    print("PASS cache records, fixtures, ordering, medians, rates and submission counts")


if __name__=="__main__":main()
