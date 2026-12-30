"""Warm matched E97/E101 runs with counterbalanced order, no prefix sharing."""
from pathlib import Path
from statistics import median
import hashlib
import json
import math
import struct
import subprocess
import sys

import perf
from perf import check,idle_required

ROOT=Path("build/capture")
BASIC=["vector-replay","indexed-replay","vector-batch","indexed-batch"]
COMP=["vector-replay","indexed-replay","specialized","external"]


def describe(path,opt):
    m=json.loads((path/"manifest.json").read_text())
    check(m["optimization"]==opt and m["prefill"]["width"]==5 and m["step"]["capacity"]==16,"image")
    digest=hashlib.sha256((path/"run").read_bytes()).hexdigest()
    print("image",path,opt,"binary",digest,"constants",m["weights_sha256"],"dispatches",m["dispatches"])
    return m["weights_sha256"]


def linked(path,mode,order,prompts):
    with subprocess.Popen([path/"run",mode],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
        def request(i,n):
            p.stdin.write(struct.pack("<9I",i%2,5,n,0xffffffff,*prompts[i]))
            p.stdin.flush()
            f=p.stdout.readline().split()
            check(len(f)==6+n and list(map(int,f[:3]))==[n,0,1 if mode=="replay" else n],"request")
            first,total,gpu=map(float,f[3:6])
            check(0<gpu<=total*1.05 and 0<first<=total,"timestamp")
            return dict(first=first,total=total,gpu=gpu,ids=list(map(int,f[6:])))
        for i in order:
            one=request(i,1) if mode=="replay" else None
            r=request(i,12)
            if one:
                check(one["ids"]==r["ids"][:1],"first ID")
                r["first"]=one["total"]
            yield r
        p.stdin.close()
        check(p.wait(timeout=15)==0,"native process")


def engine(name,paths,order,prompts):
    if name in ("specialized","external"):
        yield from perf.control(name,order)
    else:
        opt,mode=name.split("-")
        yield from linked(paths[opt],mode,order,prompts)


def collect(kind,paths,prompts):
    check(describe(paths["vector"],"vector")==describe(paths["indexed"],"indexed"),"weight drift")
    print("model",kind,"raw prompts",prompts)
    rows=[]
    ids={}
    groups={"qwen3":[[0,1],[2]],"stories":[[0,1]],"reverse":[[3]]}[kind]
    for panel in [i for group in groups for i in group]:
        names=COMP if panel>=2 else BASIC
        sequence=[(j+panel)%len(prompts) for j in range(12)]
        # Four rotations for each of three prompts. Reverse the second panel.
        order=[0,1]+sequence
        engines={n:engine(n,paths,order,prompts) for n in names}
        for j,i in enumerate(order):
            leading=(j-2)%4
            rotation=names[leading:]+names[:leading]
            if panel%2:
                rotation=rotation[::-1]
            idle_required()
            for n in rotation:
                r=next(engines[n])
                check(len(r["ids"])==12 and ids.setdefault(i,r["ids"])==r["ids"],"greedy drift "+n)
                if j>=2:
                    r.update(name=n,panel=panel,trial=j-2,prompt=i)
                    print("sample",json.dumps(r,sort_keys=True),flush=True)
                    rows.append(r)
        for g in engines.values():
            check(next(g,None) is None,"excess sample")
        idle_required()
    review(rows,kind,groups)


def review(rows,kind,groups):
    truth={}
    for r in rows:
        check(len(r["ids"])==12 and truth.setdefault(r["prompt"],r["ids"])==r["ids"],"ID mismatch")
        check(math.isfinite(r["total"]+r["first"]) and min(r["total"],r["first"])>0,"time")
    check(len(rows)==sum(map(len,groups))*48,"sample count")
    for group in groups:
        names=COMP if group[0]>=2 else BASIC
        print("panels",group,flush=True)
        times={}
        for name in names:
            data=[r for r in rows if r["panel"] in group and r["name"]==name]
            times[name]={(r["panel"],r["trial"]):r["total"] for r in data}
            check(len(times[name])==len(data)==12*len(group),"sample coverage")
            check(all(r["prompt"]==(r["trial"]+r["panel"])%(2 if kind=="stories" else 3) for r in data),"prompt")
            t=sorted(times[name].values())
            decode=[11000/(r["total"]-r["first"]) for r in data if r["total"]>r["first"]]
            print(name,"N",len(t),"first_ms",round(median(r["first"] for r in data),3),
                  "total_ms",round(median(t),3),"p95",round(t[math.ceil(.95*len(t))-1],3),
                  "gpu_ms",round(median(r["gpu"] for r in data),3) if "gpu" in data[0] else "-",
                  "request_tps",round(median(12000/x for x in t),2),
                  "decode_tps",round(median(decode),2) if decode else "-","usable",len(decode))
        pairs=[(names[0],names[1]),(names[2],names[1]),(names[3],names[1])]
        if names==BASIC:
            pairs.append((names[2],names[3]))
        for before,after in pairs:
            ratios=[x/times[after][k] for k,x in times[before].items()]
            print(before,"->",after,"paired speedup",round(median(ratios),4),
                  "wins",sum(x>1 for x in ratios),"/",len(ratios))
    print("PASS",kind,len(rows),"requests, identical IDs per prompt",truth)


if __name__=="__main__":
    if sys.argv[1] in ("qwen3","reverse"):
        perf.prompts.append(perf.tok.encode("The capital of Italy is").ids)
        collect(sys.argv[1],dict(vector=ROOT/"e97",indexed=ROOT/"e101"),perf.prompts)
    elif sys.argv[1]=="stories":
        collect("stories",dict(vector=Path((perf.ROOT/"quantized.linked").read_text().strip()),
                               indexed=Path(sys.argv[2])),[[1,2,3,4,5],[5,7,11,13,17]])
    else:
        raise ValueError("select qwen3, stories or reverse")
