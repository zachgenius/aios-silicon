"""Independent offline checks of E152 and E157 timings and workload identity."""
import ast
from itertools import permutations
from math import isclose,isfinite
from pathlib import Path
from statistics import median
from probes import check


def trace(name):
    rows=Path("results/2026-12-24-isa-"+name+".txt").read_text().splitlines()
    check("Clean working tree" in rows and rows[-1]=="Suite exit=0","trace")
    return rows


def audit(lines,names,k):
    timings={name:[] for name in names}
    orders=[]
    check(len(lines)==21,"trial count")
    for j in range(-1,6):
        order=[]
        for line in lines[(j+1)*3:(j+2)*3]:
            if "aios" in names:
                _,rep,name,values=line.split(maxsplit=3)
                data=ast.literal_eval(values)
                a,b,d=[data[x] for x in ("first_ms","total_ms","decode_tps")]
            else:
                _,size,count,rep,name,submits,x,y,p,t,tag,match=line.split()
                a,b,d=map(float,(x,y,t))
                check([int(size),int(count),int(match)]==[4096,k,k] and tag=="matched","reply")
                check(int(submits)==(0 if name=="llama" else 17) and isclose(4096000/a,float(p)),"prefill")
            check(int(rep)==j and isfinite(b) and 0<a<b and isclose(d,1000*(k-1)/(b-a)),"rates")
            order.append(name)
            if j>=0:timings[name].append((a,b,d))
        check(set(order)==set(names),"names")
        if j>=0:orders.append(tuple(order))
    check(set(orders)==set(permutations(names)),"balance")
    for name,rows in timings.items():
        print(k,name,"ms first and total, decode t/s",*(round(median(x),4) for x in zip(*rows)))
    return timings


def main():
    kv=trace("matched-kv")
    lines=trace("matrix-bench")
    verified=trace("matrix-verify")
    def unique(data,prefix):
        value,=[x[len(prefix):] for x in data if x.startswith(prefix)]
        return value
    host=unique(lines,"binary matrix ")
    check(host==unique(lines,"binary native ")==unique([x for x in kv if len(x.split())==2],"aios "),"host")
    check(unique(verified,"window "+host+" tile ")==unique(lines,"projection matrix ")
          !=unique(lines,"projection native "),"tile")
    check(unique(lines,"binary llama ")==unique([x for x in kv if len(x.split())==2],"f16 "),"reference")
    ids=ast.literal_eval(unique(kv,"aios ids "))
    check(len(ids)==64 and all(ast.literal_eval(unique(kv,key+" ids "))==ids
          for key in ("f16","f32")),"KV match")
    for key in ("f16","f32"):
        check(any("K ("+key+")" in x and "V ("+key+")" in x for x in kv),"cache format")
    check(any("K (f16)" in x and "V (f16)" in x for x in lines),"default cache")
    audit([x for x in kv if x.startswith("trial ")],["aios","f16","f32"],64)
    check(unique(lines,"panel 4096 64 prompt hash ").split()[0]==unique(kv,"payload "),"workload")
    check([ast.literal_eval(x[10:]) for x in lines if x.startswith("reference ")]==[ids[:12],ids],"IDs")
    for k in (12,64):
        rows=audit([x for x in lines if x.startswith(f"trial 4096 {k} ")],["matrix","native","llama"],k)
        for key in ("native","llama"):
            pairs=list(zip(rows[key],rows["matrix"],strict=True))
            for i,phase in enumerate(("first","total")):
                r=[x[i]/y[i] for x,y in pairs]
                print(k,phase,key,"/ matrix",round(median(r),5),"wins",sum(x>1 for x in r),
                      "paired difference ms",round(median(x[i]-y[i] for x,y in pairs),3))
            print(k,key,"minus matrix decode ms",round(median((x[1]-x[0])-(y[1]-y[0]) for x,y in pairs),3))
    print("PASS 54 timed + 9 warm, complete orders, rate identities, output IDs and image linkage")


if __name__=="__main__":
    main()
