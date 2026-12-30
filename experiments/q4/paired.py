"""Interleave the frozen E54 or E59 and batched runners, never executing two requests concurrently."""
from contextlib import ExitStack
from statistics import median
import json
import subprocess
import time
import os

from study import PROMPTS, Text, check, command, environment, idle_required, load_snapshot, parse, request


def one(p, ids):
    idle_required()
    wire=request(ids,16)
    start=time.monotonic()
    p.stdin.write(wire)
    p.stdin.flush()
    reply=p.stdout.readline()
    wall=1000*(time.monotonic()-start)
    first,decode,out=parse(reply)
    check(len(out)==16 and wall+.02>=first+decode and min(first,decode)>0,"response")
    idle_required()
    return dict(first=first,decode=decode,wall=wall,out=out)


def summarize(rows):
    for i in range(3):
        subset=[r for r in rows if r["prompt"]==i]
        check([r["round"] for r in subset]==list(range(4)),"round coverage")
        for r in subset:
            check(r["original"]["out"]==r["batch"]["out"],"greedy mismatch")
            check(r["leader"]==("original" if (i+r["round"])%2==0 else "batch"),"order")
        for key in ("first","decode","wall"):
            a=[r["original"][key] for r in subset]
            b=[r["batch"][key] for r in subset]
            print("paired",i,key,"median_ms",round(median(a),2),round(median(b),2),
                  "batch wins",sum(x>y for x,y in zip(a,b)),"of",len(a),
                  "median ratio",round(median(x/y for x,y in zip(a,b)),3))
    check(len(rows)==12,"paired trials")
    print("paired PASS",len(rows))


def main():
    idle_required()
    frozen=os.environ.get("Q4_STAGE")=="frozen"
    if frozen:
        print("original=56bb86d batch=current default")
    tok=Text()
    prompts=[tok.encode(s) for s in PROMPTS]
    print("paired prompts",prompts)
    modes=["original","batch"]
    rows=[]
    load_snapshot()
    with ExitStack() as stack:
        engines={}
        for mode in modes:
            cmd,cwd=command("e59" if frozen and mode=="original" else mode)
            proc=stack.enter_context(subprocess.Popen(cmd,cwd=cwd,env=environment(mode),
                                      stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True))
            engines[mode]=proc
            for ids in prompts:
                one(proc,ids)
        for t in range(4):
            for j in range(3):
                i=(j+t)%3
                order=modes[::-1] if (i+t)%2 else modes
                row=dict(prompt=i,round=t,leader=order[0])
                for mode in order:
                    row[mode]=one(engines[mode],prompts[i])
                check(row["original"]["out"]==row["batch"]["out"],"greedy mismatch")
                rows.append(row)
                print("pair",json.dumps(row),flush=True)
            load_snapshot()
        for p in engines.values():
            p.stdin.close()
            check(p.wait()==0,"runner exit")
    summarize(rows)


if __name__=="__main__":
    main()
