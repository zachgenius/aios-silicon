"""Warm paired native request timing on verified, bounded step images."""
from pathlib import Path
import hashlib
import json
import math
from statistics import median,quantiles
import struct
import subprocess
import sys

from checked_replay import NO_EOS,reply,request
from ir import check


def benchmark(root,reverse,*,pruned=False):
    mode="pruned_pair" if pruned else "paired"
    report=json.loads((root/"verification.json").read_text())
    capacity=report["context"]
    check(report["autonomous"]["terminal_bytes_exact"] and capacity in (8,16),"expected verified replay image")
    records=list(struct.iter_unpack("<IIq",(root/"sample.bin").read_bytes()))
    check(len(records)==4*capacity and hashlib.sha256((root/"sample.bin").read_bytes()).hexdigest()==report["request_sha256"],
          "unexpected sample length or digest")
    print("binary SHA256",hashlib.sha256((root/"run").read_bytes()).hexdigest(),"sample SHA256",report["request_sha256"])
    cases=[]
    for stream,ids in enumerate(report["continuations"]):
        tokens=[tok for s,_,tok in records[:2*capacity] if s==stream and tok>=0]
        check(len(tokens) in (2,5) and len(tokens)+len(ids)==capacity+1,"unexpected workload")
        for count in (1,len(ids)):
            cases.append((tokens,ids[:count]))
    check(len(cases)==4,"expected two verified prompts")
    if pruned:
        check(report["pruned"]["terminal_bytes_exact"] and capacity==16,"expected verified prompt prefix")
        # Hold total positions and the entire input sequence constant within each
        # stream. Move a verified prefix of greedy outputs into the prompt.
        def extend(case,n):
            tokens,ids=case
            full=tokens+ids
            check(len(tokens)<=n<=capacity,"invalid prefix")
            return full[:n],full[n:]
        cases=[cases[1],extend(cases[1],10),cases[3],extend(cases[3],16)]
    # First four pairs warm both paths. Alternate traversal each round
    # so each shape has three control-first and three candidate-first samples.
    order=[j for r in range(7) for j in (range(3,-1,-1) if (r+reverse)%2 else range(4))]
    payload=b"".join(request(j//2,cases[j][0],len(cases[j][1])) for j in order)
    print("binary",root,"reverse",reverse,"paired requests",len(order),"warmup",4)
    proc=subprocess.run([(root/"run").resolve(),mode],input=payload,capture_output=True,
                        cwd="/",timeout=600,check=True)
    print(proc.stderr.decode().strip())
    lines=proc.stdout.splitlines()
    check(len(lines)==2*len(order) and f"requests=28 mode={mode}".encode() in proc.stderr,"pair count")
    rows=[[] for _ in cases]
    for i,j in enumerate(order):
        a,b=lines[2*i:2*i+2]
        tokens,ids=cases[j]
        steps=len(tokens)+len(ids)-1
        control=reply(b if i%2 else a,ids,NO_EOS,1 if pruned else steps)
        candidate=reply(a if i%2 else b,ids,NO_EOS,1)
        check(all(math.isfinite(t) and t>0 for t in control+candidate),"invalid timer")
        if i>=4:
            rows[j].append((control[1],candidate[1],control[2],candidate[2],control[0],candidate[0],i%2))
    for j,samples in enumerate(rows):
        tokens,ids=cases[j]
        check(len(samples)==6 and sum(row[-1] for row in samples)==3,"unbalanced order")
        names=("replay","pruned") if pruned else ("host","replay")
        a,b=names
        print(f"samples [{a} wall, {b} wall, {a} gpu, {b} gpu, {a} first, {b} first, {b} first in pair]",samples)
        savings=[h-r for h,r,*_ in samples]
        quartiles=quantiles(savings,n=4,method="inclusive")
        result=dict(prompt=len(tokens),outputs=len(ids),submissions=[1 if pruned else len(tokens)+len(ids)-1,1],
                    wall_ms=[median(col) for col in list(zip(*samples))[:2]],
                    gpu_ms=[median(col) for col in list(zip(*samples))[2:4]],
                    savings_ms=quartiles,percent=median(100*(h-r)/h for h,r,*_ in samples),
                    wins=sum(x>0 for x in savings))
        print("summary",json.dumps(result))


if __name__=="__main__":
    check(sys.argv[2:] in ([],["--pruned"]),"expected suite and optional --pruned")
    suite=Path(sys.argv[1])
    models=["pythia70m","smollm2","qwen3"]
    for reverse in (0,1):
        for model in (models[::-1] if reverse else models):
            benchmark(suite/model,reverse,pruned="--pruned" in sys.argv[2:])
