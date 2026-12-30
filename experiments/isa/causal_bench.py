"""E151. Six resident controls in a balanced order, one request in flight."""
from contextlib import ExitStack
import hashlib
import math
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
from causal_groups import submissions
from causal_block import env,ROOT,BASE,record,prompt,check,digest
from perf_window import idle_required
from probes import folder

PERF=Path("build/capture/perf")
NAMES=["e125","compiler","native","group4","group16","llama"]


def launch(ctx,names):
    procs={}
    logs={}
    logdir=Path(ctx.enter_context(tempfile.TemporaryDirectory(dir="build/isa")))
    for name in names:
        image=folder(name) if name in ("matrix","shared") else BASE if name=="e125" else ROOT
        path=PERF/"external-4k" if name=="llama" else image/"window"
        if name in ("matrix","native","shared"):
            print("projection",name,digest((image/"squareFragments.archive").read_bytes()))
        settings=env("compiler" if name=="compiler" else "native")
        settings["AIOS_PREFILL_GROUP"]=str(group(name))
        print("binary",name,digest(path.read_bytes()))
        logs[name]=logdir/name
        log=ctx.enter_context(logs[name].open("wb"))
        cmd=[path] if name=="llama" else [path,"generate"]
        procs[name]=ctx.enter_context(subprocess.Popen(cmd,env=settings,stdin=subprocess.PIPE,
                                                      stdout=subprocess.PIPE,stderr=log))
    return procs,logs


def group(name):
    return int(name[5:]) if name.startswith("group") else 1


def panel(procs,n,k):
    tokens=prompt(n)
    data=record(tokens,k)
    text=(f"{k} {n} "+" ".join(map(str,tokens))+"\n").encode()
    print("panel",n,k,"prompt hash",digest(data),"suffix",tokens[-5:])
    names=list(procs)
    metrics={name:[] for name in names}
    reference=None
    for j in range(-1,6):
        idle_required()
        if len(names)==3:
            order=names[j%3:]+names[:j%3]
            if j>=3:order.reverse()
        else:
            order=names if j<0 else [names[(i+j)%6] for i in (0,1,5,2,4,3)]
        for name in order:
            p=procs[name]
            p.stdin.write(text if name=="llama" else data)
            p.stdin.flush()
            f=p.stdout.readline().split()
            if name=="llama":
                check(len(f)==k+2,"llama response")
                a,b,*ids=f
                submits=0
            else:
                check(len(f)==k+7,"native response "+name)
                submits=submissions(n,k,group(name))
                check(list(map(int,f[:3]))==[n,k,submits],"request accounting")
                a,b=f[3:5]
                ids=f[7:]
            first,total=float(a),float(b)
            check(0<first<total and math.isfinite(total),"timer")
            ids=list(map(int,ids))
            if reference is None:
                reference=ids
                print("reference",ids)
            agree=sum(x==y for x,y in zip(reference,ids,strict=True))
            check(agree==k or (name=="llama" and len(names)==6),"native ID drift")
            row=(first,total,1000*n/first,1000*(k-1)/(total-first))
            print("trial",n,k,j,name,submits,*row,"matched",agree)
            if j>=0:metrics[name].append(row)
    for name,rows in metrics.items():
        print("median",n,k,name,"first_ms request_ms prompt_tps decode_tps",*map(median,zip(*rows)))
    pairs=[("compiler","native"),("e125","native"),("native","group4"),
           ("native","group16"),("e125","group16"),("llama","group16")]
    if len(names)==3:
        pairs=[("native",names[1]),("llama",names[1])]
    for control,candidate in pairs:
        r=[a[1]/b[1] for a,b in zip(metrics[control],metrics[candidate],strict=True)]
        print("paired",n,k,control,candidate,"ratio",median(r),"wins",sum(x>1 for x in r))


def main(long,candidate=None):
    idle_required()
    with (PERF/"compare.gguf").open("rb") as f:
        sha=hashlib.file_digest(f,"sha256").hexdigest()
    check(sha=="0e5694b8d66c308be7ddb68a052acf3ede5151db6d4a2ef9879305d3b04ee89f","BF16 repack")
    print("verified llama BF16 control",sha,"square tile, default llama cache")
    with ExitStack() as ctx:
        procs,logs=launch(ctx,["native",candidate,"llama"] if candidate else NAMES)
        panels=[(4096,64)] if long else [(5,12),(4096,12)]
        for n,k in ([(4096,12),(4096,64)] if candidate else panels):
            panel(procs,n,k)
        for p in procs.values():
            p.stdin.close()
            check(p.wait(timeout=30)==0,"engine exit")
        for name,path in logs.items():
            lines=path.read_text().splitlines()
            if name=="llama":
                check(any("offloaded 29/29" in s for s in lines),"llama placement")
                for line in lines:
                    if "offloaded" in line or "cells," in line or "n_ubatch " in line:print(line[:180])
            else:
                check(any("Apple M3 Max" in s for s in lines),"GPU placement")
                if name=="shared":
                    stats=[s for s in lines if s.startswith("packing ")]
                    check(len(stats)==14 and len(set(stats))==1 and "reused=1329" in stats[0],"reuse")
                    print("shared requests",len(stats),stats[0])
                if name!="e125":
                    key="compiler" if name=="compiler" else "native"
                    check(any("policy="+key in s for s in lines),"policy")
    idle_required()
    print("PASS balanced panels, engine exits and placement")


if __name__=="__main__":
    main("--long" in sys.argv,"shared" if "--shared" in sys.argv else "matrix" if "--matrix" in sys.argv else None)
