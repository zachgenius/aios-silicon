"""Warm, single-request Qwen3 comparison using identical raw IDs."""
import json
from pathlib import Path
import struct
import subprocess
import sys
import time

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"q4"))
from load_guard import idle_required

ROOT=Path("build/capture/perf")
IMAGE=Path((ROOT/"current").read_text().strip())
CAP=12
TRIALS=3
tok=Tokenizer.from_file("models/qwen3/tokenizer.json")
prompts=[tok.encode(f"The capital of {place} is").ids for place in ("France","Japan")]


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def generic(name,order):
    # One discarded 16-position warm-up and three measured requests fit the
    # production binary's hard limit of 64 records. Each request resets state.
    raw=name=="pipe"
    mode="cpu" if name=="cpu" else "gpu"
    args=[IMAGE/("run" if raw else "timed"),mode]
    with subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
        for i in order:
            ids=prompts[i]
            n=len(ids)
            steps=n+CAP-1
            inputs=b"".join(struct.pack("<IIq",0,int(j==0),token)
                            for j,token in enumerate(ids+[-1]*(CAP-1)))
            start=time.perf_counter()
            p.stdin.write(inputs)
            p.stdin.flush()
            if raw:
                a=p.stdout.read(n*151936*4)
                middle=time.perf_counter()
                b=p.stdout.read((CAP-1)*151936*4)
                end=time.perf_counter()
                scores=np.frombuffer(a+b,dtype="<f4").reshape(steps,151936)
                out=scores[n-1:].argmax(axis=1).tolist()
                yield dict(first=(middle-start)*1e3,total=(end-start)*1e3,ids=out)
            else:
                rows=[p.stdout.readline().split() for _ in range(steps)]
                check(all(len(row)==4 for row in rows),"incomplete timed record")
                out=[int(r[0]) for r in rows[n-1:]]
                t,g,e=np.array([list(map(float,r[1:])) for r in rows]).T
                check((t>0).all() and (mode=="cpu" or (g>0).all()),"timer")
                yield dict(first=float(t[:n].sum()),total=float(t.sum()),ids=out,
                           gpu_ms=float(g[n:].mean()),setup_ms=float(e[n:].mean()))
        p.stdin.close()
        check(p.wait(timeout=10)==0,"native process")


def control(name,order):
    with (ROOT/(name+".log")).open("w") as f,subprocess.Popen(
            [ROOT/name],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=f,text=True) as p:
        for i in order:
            ids=prompts[i]
            print(CAP,len(ids),*ids,file=p.stdin,flush=True)
            row=p.stdout.readline().split()
            check(len(row)==CAP+2,"control failed "+name+" "+str(row))
            yield dict(first=float(row[0]),total=float(row[1]),ids=list(map(int,row[2:])))
        p.stdin.close()
        check(p.wait(timeout=20)==0,"control process")
    if name=="external":
        info=(ROOT/(name+".log")).read_text()
        evidence=[s for s in info.splitlines() if "offloaded" in s or "Metal0 model buffer" in s]
        print("llama.cpp",evidence)
        check(any("offloaded" in s for s in evidence),"verify offload")


def run():
    print("image",IMAGE,"context 16 prompts",prompts,"cap",CAP)
    print("no prefix reuse, first request discarded per block")
    check(all(len(x)==5 for x in prompts),"prompt drift")
    engines=["gpu","specialized","external","pipe"]
    for repeat,sequence in enumerate((engines,engines[::-1])):
        for name in sequence:
            idle_required()
            order=[repeat,repeat,1-repeat,repeat]
            print("begin",name,repeat,flush=True)
            stream=control(name,order) if name in ("specialized","external") else generic(name,order)
            for j,row in enumerate(stream):
                if j==0:
                    continue
                row.update(name=name,repeat=repeat,trial=j,prompt=order[j])
                print("q3",json.dumps(row,sort_keys=True),flush=True)
            idle_required()
    for repeat in range(1):
        idle_required()
        order=[1,0,1,0]
        for j,row in enumerate(generic("cpu",order)):
            if j:
                row.update(name="cpu",repeat=repeat,trial=j,prompt=order[j])
                print("q3",json.dumps(row,sort_keys=True),flush=True)
    idle_required()
    print("PASS benchmark collection")


if __name__=="__main__":
    run()
