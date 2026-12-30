"""Review E391 raw timings offline, including the predeclared interference screen."""
from collections import Counter,defaultdict
from itertools import permutations
from math import ceil,isfinite
from pathlib import Path
from statistics import median
import json
import sys

KEYS=("base","split","sample","chain","old","llama")


def order(r):
    # Balanced Latin square. Each ordered neighbour occurs once within
    # the six permutations and each worker sees every slot per input.
    return [KEYS[(r+j)%6] for j in (0,1,5,2,4,3)]


def require(ok,why):
    if not ok:
        raise ValueError(why)


def delta(a,b):
    return [x/y-1 for x,y in zip(a,b,strict=True)]


def summary(label,a,b):
    dif=delta(a,b)
    spread=sorted(map(abs,dif))[ceil(.75*len(dif))-1]
    print(label,"paired %",round(100*median(dif),3),"p75 abs %",round(100*spread,3),
          "wins",sum(x<0 for x in dif),"of",len(dif))
    return spread


def panel(label,group):
    print("review",label,len(group))
    def field(tag,i):
        return [v[tag][i] for _,_,_,_,v in group]
    for tag in KEYS:
        columns=list(zip(*(v[tag] for _,_,_,_,v in group),strict=True))
        print(tag,"medians",*[round(median(c),4) for c in columns],
              "wall range",round(min(columns[0]),3),round(max(columns[0]),3))
    def steps(tag):
        return [(v[tag][5] if tag!="llama" else v[tag][1]-v[tag][2])/(k-1)
                for _,_,_,k,v in group]
    for tag in ("sample","old","llama"):
        x=steps(tag)
        print(tag,"feedback ms",round(median(x),5),"tok/s",round(1000/median(x),2),
              "range",round(min(x),4),round(max(x),4))
    errors=[]
    for a,b in (("split","base"),("sample","split"),("sample","base"),("old","chain")):
        errors.append(summary(a+"/"+b+" GPU",field(a,2),field(b,2)))
    errors.append(summary("same feedback",steps("sample"),steps("old")))
    ref=field("llama",0)
    summary("full request",field("base",0),ref)
    summary("feedback GPU/llama elapsed",steps("sample"),steps("llama"))
    wall=median(delta(field("base",0),ref))
    tail=median(delta(steps("sample"),steps("llama")))
    limit=min(.04,abs(wall),abs(tail))
    accepted=max(errors)<limit
    print("screen",label,"threshold %",round(100*limit,3),"worst p75 %",
          round(100*max(errors),3),"usable" if accepted else "inconclusive")
    return accepted


def report(trials,held):
    require(len(trials)==(49 if held else 25) and trials[0][0]==-1,"warmup or trial count")
    groups=defaultdict(list)
    by_input=defaultdict(list)
    for j,row in enumerate(trials):
        r,name,n,k,v=row
        require(1<=n and k>1 and n+k<=65 and set(v)==set(KEYS),"shape")
        for tag,values in v.items():
            require(all(isfinite(x) for x in values) and min(values[:3])>0,"time")
            if tag in ("sample","old"):
                _,_,gpu,first,gap,tail,outside=values
                require(first>0 and gap>=0 and tail>0 and outside>=-.002*gpu-1.e-6
                        and abs(gpu-first-gap-tail-outside)<.000005,"phase span")
            else:
                require(len(values)==3,"unexpected counter")
        require(v["llama"][1]>v["llama"][2],"llama time")
        if j:
            groups["held" if held else (n,k)].append(row)
            by_input[name,n,k].append((r,tuple(v)))
    require(len(by_input)==(8 if held else 4),"input count")
    if held:
        require(all(8<=n<=21 and k==33 for name,n,k in by_input),"held lengths")
    else:
        require(set(groups)=={(6,59),(32,33)} and all(len(rows)==12 for rows in groups.values()),"E336")
    for schedule in by_input.values():
        require(sorted(r for r,_ in schedule)==list(range(6)),"round coverage")
        orders=[order for _,order in schedule]
        require(all(set(col)==set(KEYS) for col in zip(*orders,strict=True)),"order positions")
        edges=Counter(edge for order in orders for edge in zip(order,order[1:]))
        require(edges==Counter(permutations(KEYS,2)),"adjacent order")
    return [panel(label,rows) for label,rows in groups.items()]


if __name__=="__main__":
    require(len(sys.argv)>1,"supply one or more timing traces")
    for path in sys.argv[1:]:
        lines=Path(path).read_text().splitlines()
        require("Clean working tree" in lines and lines[-1]=="Suite exit=0","invalid trace")
        data=[json.loads(s[7:]) for s in lines if s.startswith("timing ")]
        report(data,len(data)==49)
