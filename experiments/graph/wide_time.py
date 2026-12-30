"""E307–308. Compare widths, then sample only attention on the same decode step."""
from contextlib import ExitStack
import os
import sys
from pathlib import Path
import random
import subprocess
import tempfile
import time

from pair_time import (read,unpack,snapshot,worker,verify,wire,root,fixture,fingerprint,
                       ids,check,digest)
from wide_check import image,cache

cases={"base":("mixed","stock"),"wide":("mixed","stock"),"llama":("default","stock"),
       "am":("mixed","feedback"),"lm":("default","feedback")}


matched=sys.argv[1:]==["matched"]
if matched:
    cases={"wide":("mixed","stock"),"llama":("default","stock"),
           "am":("mixed","full"),"lm":("default","full"),
           "aa":("mixed","attention"),"la":("default","attention")}


def launch(engine,mode,wide,inspect=False):
    args,env=worker(engine,mode,inspect)
    if engine=="mixed" and wide:
        args[0]=(wide if mode=="stock" else root/"wide")/"window"
    return args,env


def scores():
    wide=image("wide")[0] if matched else None
    for engine,n in (("mixed",32),("default",2)):
        for mode in (("stock","full","attention") if matched else ("stock","feedback")):
            args,env=launch(engine,mode,wide,True)
            p=subprocess.run(args,env=env,input=wire(engine,n),capture_output=True,timeout=120)
            check(p.returncode==0,p.stderr.decode()[-600:])
            verify(engine,mode,p.stderr.decode(),True)
            if mode=="stock":ref=p.stdout
            check(len(p.stdout)==n*151936*4 and p.stdout==ref,"meter score drift")
            if matched and engine=="mixed":
                check(digest(ref)=="da46e010201fcbc4176d954988b48e2e28c75b51a18831a2320a9de08c6d0ee3","E306 scores")
                state=cache(args[0].parent,wire(engine,n),946634752,env)
                check(state=="ef11e75db0223274311541d7b1d3f692d8a7dbcc3e63c64b910e6611d6c5ea45","E306 state")
                print("state",mode,946634752,state)
            print("logits",engine,mode,n,digest(p.stdout))


def panel(traced):
    count=4 if traced else 8
    _,base=image("mixed")
    wide,plan=image("wide")
    check(plan["weights_sha256"]==base["weights_sha256"],"weights")
    check(fixture=="7eee498a35906b5b240de7bd7b2472d9e7ba8ebbc23da058e1f8e4f6b8880db0","fixture")
    print("fixture",fixture,"rounds",count)
    rng=random.Random(308 if traced else 307)
    order=list(cases)
    gold=None
    processes,logs={},{}
    with tempfile.TemporaryDirectory(dir=root) as tmp, ExitStack() as stack:
        try:
            for j in range(-1,count):
                if j>=0:
                    if j%2:order.reverse()
                    else:rng.shuffle(order)
                for name in order:
                    engine,mode=cases[name]
                    data=wire(engine,32)
                    if j<0:
                        args,env=launch(engine,mode,wide if matched or name=="wide" else None)
                        logs[name]=Path(tmp)/name
                        f=stack.enter_context(logs[name].open("wb"))
                        processes[name]=stack.enter_context(subprocess.Popen(args,env=env,stdin=subprocess.PIPE,
                                                             stdout=subprocess.PIPE,stderr=f))
                        print("worker",name,digest(args[0].read_bytes()),processes[name].pid)
                    time.sleep(.24)
                    start=time.monotonic_ns()
                    try:line=read(processes[name],data)
                    except Exception:
                        print(logs[name].read_text()[-800:])
                        raise
                    end=time.monotonic_ns()
                    wall=(end-start)/1e6
                    if engine=="mixed":
                        out,v=unpack(line,ids,32)
                        submits,first,total,fg,tg=v.tolist()
                        check(submits==(9 if matched or name=="wide" else 17),"commands")
                        dg=tg-fg
                    else:
                        a,b,*raw=line.split()
                        first,total=float(a),float(b)
                        out=list(map(int,raw))
                        fg=dg=-1
                    if gold is None:
                        gold=out
                        print("greedy",*out)
                    check(len(out)==32 and out==gold and 0<first<total<=wall+.2,"timing or history")
                    print("trial",j,name,*(round(x,6) for x in (first,total-first,wall,fg,dg)),end)
                    check(first<1550 and total-first<410,"slowdown, discard panel")
        finally:
            for p in processes.values():p.stdin.close()
        for name,p in processes.items():
            check(p.wait(timeout=30)==0,"worker")
            log=logs[name].read_text()
            e,m=cases[name]
            verify(e,m,log,False)
            if m=="stock":continue
            rows=[s.split() for s in log.splitlines() if s.startswith("pair ")]
            check(len(rows)==2*(count+1),"profile coverage")
            for i,row in enumerate(rows):
                _,idx,phase,commands,gpu,*data=row
                f=i%2
                check((int(idx),int(phase))==(i//2,f),"phase")
                expected=((8 if matched else 16),1) if e=="mixed" else (32,124)
                check(int(commands)==expected[f],"profile commands")
                proj,att,kv,rest,skip=map(int,data[::2])
                if matched:
                    check(att==(28 if f else (217 if e=="mixed" else 224)) and rest>0
                          and bool(skip)==bool(f),"attention coverage")
                    check((proj>0 and kv>0) if m=="full" else proj==kv==0,"scope")
                else:
                    check(att==28*f and proj==kv==skip==0 and bool(rest)==bool(f),"attention scope")
                print("profile",i//2-1,name,f,commands,gpu,*data)
    print("PASS matched histories, command counts and attention coverage")


if __name__=="__main__":
    snapshot()
    fingerprint()
    subprocess.run(["llama-cli","--version"],check=True)
    for f in (root/"plugins/libggml-metal.so",root/"libpair.dylib"):
        print(f.name,digest(f.read_bytes()))
    traced=os.getenv("WIDE_TRACE")=="1"
    if not traced:scores()
    panel(traced)
    snapshot()
