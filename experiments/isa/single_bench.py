"""Balanced four-way screening, then independent 4K validation with the external control."""
from contextlib import ExitStack
from pathlib import Path
from statistics import median
import math
import subprocess
import sys
import tempfile
from probes import folder
from attention_verify import IMAGE,settings,calls
from gap_graph import idle_required,fingerprint,command,placement,payload,prompt,record,check,digest

CHOICE=Path("build/isa/segment-choice")


def panel(screen,study=None,confirm=False):
    idle_required()
    n=4096
    tokens=prompt(n)
    if study:
        check(not screen and len(study)==4,"study")
        k,reps=64,4 if confirm else 8
        paths={name:(folder("scheduled" if name=="clocked" else name),16)
               if name!="default" else (None,0) for name in study}
        if "default" in paths:fingerprint()
    elif screen:
        k,reps=24,4
        paths={str(w):(folder("single32"),w) for w in (8,16,32)}
    else:
        fingerprint()
        k,reps=64,8
        chosen=int(CHOICE.read_text())
        check(chosen in (8,16,32),"width")
        paths={"single":(folder("single32"),chosen),"scheduled":(folder("scheduled"),chosen),"default":(None,0)}
    if not study:paths={"frozen":(IMAGE,0),**paths}
    names=list(paths)
    print("panel",n,k,"payload",digest(record(tokens,k)))
    with ExitStack() as ctx:
        tmp=Path(ctx.enter_context(tempfile.TemporaryDirectory(dir="build/isa")))
        jobs={}
        data={}
        results={name:[] for name in names}
        for key,(root,w) in paths.items():
            if root:
                exe=root/("clocked" if key=="clocked" else "window")
                cmd=[exe,"generate"]
                cfg=dict(settings(512),AIOS_SEGMENT=str(w))
                print("image",key,w,digest(exe.read_bytes()))
            else:
                cmd,cfg=command("default")
            log=ctx.enter_context((tmp/key).open("wb"))
            data[key]=payload("aios" if root else "default",tokens,k)
            jobs[key]=ctx.enter_context(subprocess.Popen(cmd,env=cfg,stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE,stderr=log))
        ids=None
        for j in range(-1,reps):
            idle_required()
            for idx in (0,1,3,2):
                if confirm:
                    # Fixed pause before every request, independent of its engine or speed.
                    import time
                    time.sleep(3)
                name=names[(idx+j)%4]
                p=jobs[name]
                p.stdin.write(data[name])
                p.stdin.flush()
                f=p.stdout.readline().split()
                if name=="default":
                    first,total=map(float,f[:2])
                    gpu=0.
                    output=f[2:]
                else:
                    check(list(map(int,f[:3]))==[n,k,17],"submissions")
                    first,total,gpu,all_gpu=map(float,f[3:7])
                    check(0<gpu<=first and gpu<all_gpu<=total,"timers")
                    if study:print("gpu_decode",j,name,all_gpu-gpu)
                    output=f[7:]
                check(0<first<total and math.isfinite(total) and len(output)==k,"reply")
                if ids is None:
                    ids=list(map(int,output))
                    print("reference",ids)
                check(ids==list(map(int,output)),"feedback")
                print("trial",j,name,first,total,gpu,"matched",k)
                if j>=0:results[name].append((first,total,gpu))
        for name,p in jobs.items():
            p.stdin.close()
            check(p.wait(timeout=30)==0,"worker")
            msg=(tmp/name).read_text()
            root,w=paths[name]
            placement("aios" if root else "default",msg,False)
            if root:
                check(msg.count(f"online calls={calls(n)}\n")==reps+1,"prefill")
                if w:
                    check(msg.count(f"single width={w} bytes=4 calls={28*(k-1)}\n")==reps+1,"steps")
                if study and name!="scheduled":
                    stamps=[s.split()[1:] for s in msg.splitlines() if s.startswith("encoding ")]
                    check(len(stamps)==reps+1,"clock")
                    for j,row in enumerate(stamps):print("encoding",j-1,name,*row)
                    if name=="reused":check("reusable commands=458" in msg,"ICB")
                if name=="scheduled" or study:
                    check(msg.count((root/"counts.txt").read_text())==reps+1,"schedule coverage")
                for s in msg.splitlines():
                    if s.startswith(("online slice","GPU Apple","schedule ")):print(name,s)
    idle_required()
    for key,rows in results.items():
        print("median",key,*map(median,zip(*rows)),"decode",median(1000*(k-1)/(b-a) for a,b,g in rows))
    if screen:
        win=min(names[1:],key=lambda x:median(b-a for a,b,g in results[x]))
        CHOICE.write_text(win+"\n")
        print("fastest candidate by median decode ms",win)
    print("PASS ordered timing, coverage and identical token IDs")


if __name__=="__main__":
    if "--straight" in sys.argv:panel(False,["clocked","straight","joined","reused"])
    elif "--deploy" in sys.argv:panel(False,["scheduled","straight","deployed","default"],"--confirm" in sys.argv)
    else:panel("--screen" in sys.argv)
