"""E303+. Interleaved stock, command-only and grouped GPU timing."""
from contextlib import ExitStack
from pathlib import Path
import os
import random
import subprocess
import sys
import tempfile
import time

sys.path.insert(0,"experiments/isa")
from tiles import read,unpack,snapshot
from gap_graph import fingerprint,command,payload,placement,EXE
from test_window import prompt,record
from probes import check,digest,folder

root=Path("build/pair")
original=folder("mixed")
ids=prompt(4096)
fixture=digest(record(ids,32))


def worker(engine,mode,inspect=False):
    if engine=="mixed":
        exe=original if mode=="stock" else root/"image"
        args,env=[exe/"window","scores" if inspect else "generate"],dict(os.environ)
    else:
        args,env=command(engine,inspect,EXE if mode=="stock" else root/"control")
    env.pop("PAIR_PLAN",None)
    env["PAIR_MODE"]=mode
    return args,env


def wire(engine,n):
    return record(ids,n) if engine=="mixed" else payload(engine,ids,n)


def verify(engine,mode,log,inspect):
    if engine=="mixed":
        check("GPU Apple M3 Max" in log and "paired=1" in log,"placement")
    else:
        placement(engine,log,inspect)
        check(("build/pair/plugins/libggml-metal.so" in log)==(mode!="stock"),"backend")
    if mode!="stock":
        check("meter "+mode+" ns/tick" in log,"calibration")


def scores(engine):
    n=32 if engine=="mixed" else 2
    for mode in ("stock","full"):
        args,env=worker(engine,mode,True)
        p=subprocess.run(args,env=env,input=wire(engine,n),capture_output=True,timeout=120)
        log=p.stderr.decode()
        check(p.returncode==0,log[-1000:])
        verify(engine,mode,log,True)
        check(len(p.stdout)==n*151936*4,"score rows")
        if mode=="stock":reference=p.stdout
        check(reference==p.stdout,"meter changed logits")
        print("scores",engine,mode,n,digest(p.stdout))


def panel(modes,iterations):
    engines=["mixed","default","batch256"]
    rng=random.Random(302)
    keys=[(e,m) for e in engines for m in modes]
    reference=None
    cycle=iterations==8
    orders=[]
    for j in range(iterations):
        if not j%2:rng.shuffle(keys)
        else:keys.reverse()
        orders.append(keys[:])
    # Only one metered process per engine. Each measured round has one
    # sample, full and whole request per process, in balanced order.
    def proc(e,m):
        return (e,"whole" if cycle and m!="stock" else m)
    warm=list(dict.fromkeys(proc(e,m) for e in engines for m in modes))
    plans={e:[(j,m) for j,order in enumerate(orders) for x,m in order
              if x==e and m!="stock"] for e in engines}
    with tempfile.TemporaryDirectory(dir=root) as tmp, ExitStack() as stack:
        processes={}
        logs={}
        try:
            for j,order in enumerate([warm]+orders,-1):
                for e,m in order:
                    key=proc(e,m)
                    if j<0:
                        args,env=worker(*key)
                        if cycle and m=="whole":
                            env["PAIR_PLAN"]="w"+"".join(k[0] for _,k in plans[e])
                        logs[key]=Path(tmp)/"-".join(key)
                        f=stack.enter_context(logs[key].open("wb"))
                        processes[key]=stack.enter_context(subprocess.Popen(args,env=env,stdin=subprocess.PIPE,
                                                            stdout=subprocess.PIPE,stderr=f))
                        for label in modes:
                            if proc(e,label)==key:print("worker",e,label,digest(args[0].read_bytes()))
                    time.sleep(.18)
                    start=time.monotonic()
                    try:line=read(processes[key],wire(e,32))
                    except Exception:
                        print(logs[key].read_text()[-1000:])
                        raise
                    wall=1000*(time.monotonic()-start)
                    if e=="mixed":
                        out,v=unpack(line,ids,32)
                        submits,first,total,fg,tg=v
                        check(submits==17,"submission count")
                    else:
                        a,b,*raw=line.split()
                        first,total=float(a),float(b)
                        out=list(map(int,raw))
                        fg=tg=-1
                    if reference is None:
                        reference=out
                        print("greedy",*out)
                    check(len(out)==32 and out==reference and 0<first<total<=wall+.2,"output or time")
                    print("trial",j,e,m,*(round(float(v),6) for v in (first,total-first,wall,fg,tg-fg if fg>0 else -1)))
                    # Abort the entire panel on gross drift, including warmup.
                    # Thresholds exceed the largest E299 first/decode medians by >50%.
                    check(first<1550 and total-first<410,"GPU slowdown, discard panel")
        finally:
            for p in processes.values():p.stdin.close()
        for key,p in processes.items():
            e,m=key
            check(p.wait(timeout=30)==0,"worker")
            log=logs[key].read_text()
            verify(*key,log,False)
            rows=[s for s in log.splitlines() if s.startswith("pair ")]
            plan=[(-1,m)]+(plans[e] if cycle else [(j,m) for j in range(iterations)])
            check(len(rows)==(0 if m=="stock" else 2*len(plan)),"counter coverage")
            if cycle and m=="whole":
                check([s for s in log.splitlines() if s.startswith("plan ")]==
                      [f"plan {i} {max(j,0)} {k}" for i,(j,k) in enumerate(plan)],"mode schedule")
            for s in log.splitlines():
                if s.startswith(("meter ","counter ","plan ")):print(*key,s)
            for i,row in enumerate(rows):
                _,index,f,*data=row.split()
                check(int(index)==i//2 and int(f)==i%2,"counter sequence")
                j,label=plan[i//2]
                print(e,label,"pair",j+1,f,*data)


if __name__=="__main__":
    snapshot()
    fingerprint()
    subprocess.run(["llama-cli","--version"],check=True)
    print("fixture",fixture)
    check(fixture=="7eee498a35906b5b240de7bd7b2472d9e7ba8ebbc23da058e1f8e4f6b8880db0","E299 input")
    for file in (root/"plugins/libggml-metal.so",root/"libpair.dylib",original/"window",EXE):
        print(file.name,digest(file.read_bytes()))
    if sys.argv[1]=="pair_screen":
        for name in ("mixed","default","batch256"):scores(name)
        panel(["full","whole"],2)
    else:
        panel(["stock","whole","full","sample"],8)
    snapshot()
    print("PASS matched greedy histories, placement and phase coverage")
