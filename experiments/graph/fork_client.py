"""Binary client for the optional bounded fork worker. No ML imports."""
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter_ns
import json
import math
import struct
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from hybrid_replay import check,packet
from phase_build import image,digest

ROOT=image("narrow")
SPEC=json.loads((ROOT/"resident.json").read_text())
BANK=SPEC["stride"]
VOCAB=next(x["bytes"]//4 for x in SPEC["outputs"] if not x["state"])
FRAME=2*BANK+VOCAB*4
OFF=0xffffffff


def encode(ids,choices,k,eos=OFF):
    return struct.pack("<4I"+"I"*(len(ids)+len(choices)),len(ids),len(choices),k,eos,*ids,*choices)


@contextmanager
def process(name):
    path=ROOT/name
    print("worker",name,digest(path))
    with subprocess.Popen([path],cwd="/",stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE) as p:
        try:
            yield p
        finally:
            p.stdin.close()
            p.stdout.close()
            rc=p.wait(timeout=90)
            log=p.stderr.read().decode()
            check(rc==0,log[-600:])
        # Worker summary is emitted at EOF.
        for line in log.splitlines():
            if line.startswith(("lean b=","halt requested=")):print(name,line)
        print(name,log.splitlines()[-1])


def ask(p,ids,choices,k,eos=OFF,*,dump=False):
    ranked=isinstance(choices,int)
    count=choices if ranked else len(choices)
    payload=(struct.pack("<4I"+"I"*len(ids),len(ids),count,k,eos,*ids) if ranked else
             encode(ids,choices,k,eos))
    start=perf_counter_ns()
    p.stdin.write(payload)
    p.stdin.flush()
    frames=[p.stdout.read(FRAME) for _ in range(count)] if dump else []
    line=p.stdout.readline()
    ms=(perf_counter_ns()-start)/1e6
    parts=iter(line.split())
    check(next(parts)==b"1" and int(next(parts))==count,"submission or branch count")
    elapsed,gpu=float(next(parts)),float(next(parts))
    check(all(math.isfinite(x) and x>0 for x in (ms,elapsed,gpu)),"timing")
    results=[]
    for _ in range(count):
        if ranked:
            root=int(next(parts))
            check(0<=root<VOCAB and root!=eos,"candidate")
        score,length=float(next(parts)),int(next(parts))
        check(math.isfinite(score) and 1<=length<=k,"score or count")
        tokens=[int(next(parts)) for _ in range(length)]
        check(all(0<=x<VOCAB for x in tokens) and eos not in tokens[:-1] and
              (length==k or tokens[-1]==eos),"EOS")
        results.append((root,score,tokens) if ranked else (score,tokens))
    check(not list(parts) and all(len(x)==FRAME for x in frames),"frame length")
    return results,[ms,elapsed,gpu],frames
