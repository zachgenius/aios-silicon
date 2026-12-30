"""E164. Six resident paths. Time a complete reply independently of engine clocks."""
from contextlib import ExitStack
import json
import sys
from math import isfinite
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter_ns
from gap_graph import EXE,NAMES,check,digest,command,placement,payload,prompt,record,idle_required,fingerprint

LENGTHS=(4096,256,2048)
COUNT=64


def main(equal=False):
    idle_required()
    exe=EXE.with_name("equal") if equal else EXE
    names=["aios","batch256","plain16","plain32"] if equal else NAMES
    ranks=(0,1,3,2) if equal else (0,1,5,2,4,3)
    lengths_set=(4096,) if equal else LENGTHS
    reps=8 if equal else 6
    fingerprint(exe)
    tokens={n:prompt(n) for n in lengths_set}
    requests={(n,key):payload(key,t,COUNT) for n,t in tokens.items() for key in names}
    for n,t in tokens.items():print("request",n,COUNT,digest(record(t,COUNT)))
    with ExitStack() as ctx:
        jobs={}
        logs={}
        folder=Path(ctx.enter_context(tempfile.TemporaryDirectory(dir="build/isa")))
        for key in names:
            cmd,settings=command(key,exe=exe)
            logs[key]=folder/key
            handle=ctx.enter_context(logs[key].open("wb"))
            jobs[key]=ctx.enter_context(subprocess.Popen(cmd,env=settings,stdin=subprocess.PIPE,
                                                        stdout=subprocess.PIPE,stderr=handle))
        refs={}
        # Warm largest first. No process or cache capacity changes between timed requests.
        for j in range(-1,reps):
            i=max(j,0)%len(lengths_set)
            for n in lengths_set[i:]+lengths_set[:i]:
                idle_required()
                order=names if j<0 else [names[(i+j)%len(names)] for i in ranks]
                for key in order:
                    p=jobs[key]
                    data=requests[n,key]
                    start=perf_counter_ns()
                    p.stdin.write(data)
                    p.stdin.flush()
                    reply=p.stdout.readline()
                    wall=(perf_counter_ns()-start)/1e6
                    f=reply.split()
                    gpu0=gpu=None
                    if key=="aios":
                        check(list(map(int,f[:3]))==[n,COUNT,n//256+1],"AIOS request")
                        first,total,gpu0,gpu=map(float,f[3:7])
                        check(0<gpu0<gpu and gpu0<=first and gpu<=total,"GPU timer")
                        f=f[7:]
                    else:
                        first,total=map(float,f[:2])
                        f=f[2:]
                    ids=list(map(int,f))
                    check(len(ids)==COUNT and 0<first<total<=wall+0.05 and isfinite(wall),"timing")
                    if (key,n) not in refs:
                        refs[key,n]=ids
                        print("tokens",n,key,json.dumps(ids,separators=(",",":")))
                    check(refs[key,n]==ids,"unstable generation")
                    print("trial",j,n,key,first,total,round(wall,6),gpu0,gpu)
        for key,p in jobs.items():
            p.stdin.close()
            check(p.wait(timeout=30)==0,"worker")
            placement(key,logs[key].read_text(),False)
    idle_required()
    if equal:check(len({tuple(x) for x in refs.values()})==1,"divergent histories")
    warm=len(requests)
    print("PASS",warm*reps,"timed replies and",warm,"warmups with repeatable IDs per path")


if __name__=="__main__":
    main("--equal" in sys.argv)
