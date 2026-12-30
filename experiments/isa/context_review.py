"""E249. Replay the paired measurements and screen exact candidates for this deployment."""
from pathlib import Path
import math
import re
from statistics import median

def require(condition,message):
    if not condition:raise ValueError(message)

def trace(name):
    data=Path("results","2026-12-24-"+name+".txt").read_text()
    require("Clean working tree" in data and "PASS " in data and data.rstrip().endswith("Suite exit=0"),name)
    print(name,data.splitlines()[1])
    return data

def paired(data,case,ref,key,mixed=False):
    values={}
    fixtures={}
    for line in data.splitlines():
        if not line.startswith(("mixed " if mixed else "trial ")+str(case)+" "):continue
        _,_,j,who,*rest=line.split()
        if who not in (ref,key):continue
        if mixed:
            h=rest.pop(0)
            require(fixtures.setdefault(j,h)==h,"different suffixes")
        row=list(map(float,rest))
        require(len(row)==4 and all(0<x<math.inf for x in row) and row[0]+row[1]<=row[2]+.2,"clock")
        k=(int(j),who)
        require(k not in values,"duplicate trial")
        values[k]=row
    require(set(values)=={(j,k) for j in range(6) for k in (ref,key)},"six complete pairs")
    gates=[]
    for col in (1,2):
        delta=[values[j,ref][col]-values[j,key][col] for j in range(6)]
        wins=sum(d>0 for d in delta)
        gates.append(wins>=5 and median(delta)>0)
        print(case,ref,key,("decode" if col==1 else "client"),round(median(delta),4),"ms saved",wins,"/6")
    return gates

def review():
    build=trace("e246-247-build")
    binary=re.search(r"^binary \d+ ([a-f0-9]{64})$",build,re.M)[1]
    scores=re.findall(r"^(?:base|fused|compact) 141 ([0-9a-f]{64}) ",build,re.M)
    require(len(scores)==3 and len(set(scores))==1,"full logits")
    footprint={name:int(n) for name,n in re.findall(r"^(row|rope) (\d+) ",build,re.M)}
    require(footprint==dict(row=1024*16384,rope=32831*1024),"budget")
    eligible={"fused":[],"compact":[]}
    ids={}
    for stage in ("continuous","spaced"):
        data=trace("e248-"+stage)
        for name in eligible:require("worker "+name+" "+binary in data,"trial executable")
        for n in (256,4096):
            fixture=re.search(f"^fixture {n} 32 ([a-f0-9]+)$",data,re.M)[1]
            require(ids.setdefault(n,fixture)==fixture,"fixture")
            for name in ("selected",*eligible):
                require(f"summary {n} {name} match 32 " in data,"history")
            for name in eligible:
                eligible[name].append(paired(data,n,"selected",name))
            paired(data,n,"fused","compact")
    print("Candidate screen, all four cells require at least five paired wins for the objective")
    for name,gates in eligible.items():
        print(name,footprint["rope"]+(footprint["row"] if name=="compact" else 0),
              "bytes, decode",all(x[0] for x in gates),"client",all(x[1] for x in gates))
    check=trace("e250-prefix")
    require("PASS 68 identical" in check and check.count("rejected prefix")==2,"prefix gates")
    prefix=re.search(r"^binary \d+ ([a-f0-9]{64})$",check,re.M)[1]
    warm=trace("e250-warm")
    mixed=trace("e250-mixed")
    require(all("worker static "+prefix in log for log in (warm,mixed)),"prefix binary")
    for n in (1024,4096):paired(warm,n,"selected","static")
    for mode in ("miss","restore","reuse"):paired(mixed,mode,"selected","static",True)
    windows=trace("e250-window")
    depths=trace("e250-depth")
    require(re.search(r"window 257 .*?scores (\w+)",windows)[1]==
            re.search(r"window 257 .*?scores (\w+)",depths)[1],"anchor")
    whole=trace("e251-whole")
    require("exact first 24 first 24 all 8 24" in whole and whole.count("whole depth ")==5,"control")
    print("PASS paired review, storage and control gates")

if __name__=="__main__":review()
