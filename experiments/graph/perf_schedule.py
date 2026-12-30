"""Matched 5+12 requests in both orders. Startup and warmup are excluded."""
from pathlib import Path
import json
import struct
import subprocess

import perf
from perf import ROOT,prompts,check,idle_required
from review_schedule import review


def linked(mode,order):
    path=Path((ROOT/"decoder.linked").read_text().strip())
    with subprocess.Popen([path/"run",mode],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
        def ask(i,limit):
            data=struct.pack("<9I",i,5,limit,0xffffffff,*prompts[i])
            p.stdin.write(data)
            p.stdin.flush()
            fields=p.stdout.readline().split()
            check(len(fields)==6+limit and list(map(int,fields[:3]))==
                  [limit,0,1 if mode=="replay" else limit],"request accounting")
            first,total,gpu=map(float,fields[3:6])
            return dict(first=first,total=total,gpu=gpu,ids=list(map(int,fields[6:])))
        for i in order:
            if mode=="replay":
                one=ask(i,1)
            row=ask(i,12)
            if mode=="replay":
                check(one["ids"]==row["ids"][:1],"first selection")
                row["first"]=one["total"]
            yield row
        p.stdin.close()
        check(p.wait(timeout=10)==0,"linked process")


def stream(name,order,base,vector):
    if name in ("specialized","external"):
        yield from perf.control(name,order)
    elif name in ("batch","replay"):
        yield from linked(name,order)
    else:
        perf.IMAGE=base if name=="plain" else vector
        yield from perf.generic("gpu",order)


def main():
    base=perf.IMAGE
    vector=Path((ROOT/"vector.path").read_text().strip())
    print("5+12 raw prompts",prompts)
    check(all(len(p)==5 for p in prompts),"prompt size")
    print("controls",base,vector)
    names=["plain","vector","batch","replay","specialized","external"]
    rows=[]
    for panel in range(4):
        start=panel%2
        order=[start,start,1-start,start]
        rotation=names[3:]+names[:3] if panel>=2 else names
        engines=rotation[::1-2*start]
        streams={name:stream(name,order,base,vector) for name in engines}
        # Keep all engines resident. Run each request serially and change
        # which engine leads so a temporary slowdown is less order-dependent.
        for j in range(4):
            for name in engines[j:]+engines[:j]:
                idle_required()
                x=next(streams[name])
                if j:
                    x.update(name=name,panel=panel,trial=j,prompt=order[j])
                    print("trial",json.dumps(x,sort_keys=True),flush=True)
                    rows.append(x)
        for group in streams.values():
            check(next(group,None) is None,"excess sample")
    idle_required()
    review(rows)


if __name__=="__main__":
    main()
