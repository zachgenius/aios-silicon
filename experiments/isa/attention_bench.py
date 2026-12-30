"""E170. Independent screening and confirmation runs, four balanced paths."""
from contextlib import ExitStack
import math
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
from attention_verify import IMAGE,SLICES,settings,calls
from gap_graph import idle_required,fingerprint,command,placement,payload,prompt,record,check,digest

WINNER=Path("build/isa/attention-choice")


def panel(screen):
    idle_required()
    fingerprint()
    print("fused",digest((IMAGE/"window").read_bytes()))
    for key in ("directSplit8x16","onlineMerge"):
        print(key+".archive",digest((IMAGE/(key+".archive")).read_bytes()))
    n=4096
    tokens=prompt(n)
    if screen:
        k,reps=1,4
        names=["aios",*SLICES]
    else:
        k,reps=64,8
        choice=int(WINNER.read_text())
        check(choice in SLICES,"invalid slice")
        names=["aios",choice,"default","batch256"]
    print("panel",n,k,"payload",digest(record(tokens,k)))
    with ExitStack() as ctx:
        tmp=Path(ctx.enter_context(tempfile.TemporaryDirectory(dir="build/isa")))
        jobs={}
        logs={}
        data={}
        results={name:[] for name in names}
        for name in names:
            fused=isinstance(name,int)
            cmd,cfg=([IMAGE/"window","generate"],settings(name)) if fused else command(name)
            logs[name]=tmp/str(name)
            log=ctx.enter_context(logs[name].open("wb"))
            data[name]=payload("aios" if fused else name,tokens,k)
            jobs[name]=ctx.enter_context(subprocess.Popen(cmd,env=cfg,stdin=subprocess.PIPE,
                                                          stdout=subprocess.PIPE,stderr=log))
        ids=None
        for j in range(-1,reps):
            idle_required()
            for idx in (0,1,3,2):
                name=names[(idx+j)%4]
                p=jobs[name]
                p.stdin.write(data[name])
                p.stdin.flush()
                fields=p.stdout.readline().split()
                gpu=0.
                if name in ("default","batch256"):
                    first,total=map(float,fields[:2])
                    output=fields[2:]
                else:
                    check(list(map(int,fields[:3]))==[n,k,16+int(k>1)],"request "+str(name))
                    first,total,gpu=map(float,fields[3:6])
                    check(0<gpu<=first,"GPU timer")
                    output=fields[7:]
                check(0<first<=total and math.isfinite(total) and len(output)==k,"timing")
                if ids is None:
                    ids=list(map(int,output))
                    print("reference",ids)
                check(ids==list(map(int,output)),"token mismatch")
                print("trial",j,name,first,total,gpu,"matched",k)
                if j>=0:results[name].append((first,total,gpu))
        for name,p in jobs.items():
            p.stdin.close()
            check(p.wait(timeout=30)==0,"worker")
            msg=logs[name].read_text()
            placement("aios" if isinstance(name,int) else name,msg,False)
            if isinstance(name,int):
                check(f"online slice={name} " in msg and msg.count(f"online calls={calls(n)}\n")==reps+1,
                      "coverage")
                print("coverage",name,reps+1,calls(n))
            for line in msg.splitlines():
                if line.startswith(("online slice=","GPU Apple")):print(name,line)
    idle_required()
    for name,rows in results.items():
        print("median first total prefill_gpu",name,*map(median,zip(*rows)))
        if not screen:print("decode t/s",name,median(63000/(b-a) for a,b,_ in rows))
    if screen:
        choice=min(SLICES,key=lambda s:median(a for a,_,_ in results[s]))
        WINNER.write_text(str(choice)+"\n")
        print("selected by median first",choice)
    print("PASS matched IDs throughout, ordered comparisons, exit status and dispatch coverage")


if __name__=="__main__":
    panel("--screen" in sys.argv)
