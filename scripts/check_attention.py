"""Measure trusted, compiled Linux hosts and compare every response byte."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from check_scale import PREFIX, metadata, require
from compare import request_abi


def panel(capacity):
    require(capacity in (128,2048),"expected 128 or 2048 positions")
    cases = [(8,1),(1,8),(32,1),(32,32),(128,1)]
    if capacity==2048:
        cases += [(512,1),(2048,1)]
    return cases+[(32,1)]


def run(pkg,info,cases,threads,*,counters=None,exe=None,replay=2,prefix=PREFIX):
    abi = request_abi(info)
    stride = abi.size+info["vocab"]*4
    require(all(1<=n<=len(prefix) for n,_ in cases),"missing prefix")
    payload = b"".join(abi.pack(n,k,0xffffffff,0,0,*prefix[:n],*([0]*(abi.size//4-5-n)))
                       for n,k in cases)
    proc = subprocess.run([exe or pkg/"native/host",pkg/"data.bin"],input=payload,capture_output=True,
                          check=True,timeout=600,env=dict(os.environ,AIOS_THREADS=str(threads)))
    lines = proc.stderr.splitlines()
    if counters is not None:
        counters.extend([int(x) for x in line.split()[1:]] for line in lines if line.startswith(b"ticks "))
        lines = [line for line in lines if not line.startswith(b"ticks ")]
    us = list(map(int,lines))
    require(len(us)==len(cases) and min(us)>0 and len(proc.stdout)==stride*len(cases),"timing or size")
    hashes = []
    for j,(_,n) in enumerate(cases):
        data = proc.stdout[j*stride:(j+1)*stride]
        require(abi.unpack_from(data)[3:5]==(n,0),"request status")
        hashes.append(hashlib.sha256(data).hexdigest())
    require(0<=replay<len(cases)-1 and cases[replay]==cases[-1] and hashes[replay]==hashes[-1],"replay")
    return hashes,us


def canonical_digest(pkg,meta):
    """Hash original BF16 order without changing either package on disk."""
    if not meta.get("stripes"):
        return meta["files"]["data.bin"]
    import numpy as np
    data=np.memmap(pkg/"data.bin",mode="r",dtype="u1")
    h=hashlib.sha256()
    last=0
    for off,n,k in meta["stripes"]:
        end=off+2*n*k
        require(0<=last<=off and off%2==0 and n>0 and k>0 and n%4==k%16==0
                and end<=len(data),"invalid stripe span")
        h.update(data[last:off])
        groups=data[off:end].view("<u2").reshape(n//4,k//16,4,16)
        step=max(1,(1<<20)//(8*k))
        for i in range(0,len(groups),step):
            h.update(np.ascontiguousarray(groups[i:i+step].transpose(0,2,1,3)))
        last=end
    h.update(data[last:])
    return h.hexdigest()


def measure(packages,rounds,threads):
    info = [metadata(p) for p in packages]
    first = info[0]
    cases = panel(first["capacity"])
    digest=canonical_digest(packages[0],first)
    for pkg,row in zip(packages,info,strict=True):
        require(row.get("prompt_tile")==32 and row["vocab"]>=30000 and
                all(row[k]==first[k] for k in ("capacity","source","vocab")) and
                canonical_digest(pkg,row)==digest,"different model or schedule")
    samples = [[] for _ in packages]
    expected = None
    for r in range(rounds):
        for i in range(len(packages)):
            j = (i+r)%len(packages)
            hashes,us = run(packages[j],info[j],cases,threads)
            if expected is None:
                expected = hashes
            require(hashes==expected,"different scores or IDs")
            samples[j].append(us)
            print("checked",j,us,flush=True)
    print(json.dumps(dict(capacity=first["capacity"],threads=threads,cases=cases,
                          programs=[m["program"] for m in info],weights=digest,samples_us=samples,sha256=expected)))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("packages",nargs="+",type=Path)
    cli.add_argument("--rounds",type=int,choices=range(1,9),default=1)
    cli.add_argument("--threads",type=int,choices=(1,2,4),default=4)
    args = cli.parse_args()
    measure(args.packages,args.rounds,args.threads)
