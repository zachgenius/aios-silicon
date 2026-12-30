"""Dense context measurements. The first request owns and fills all cache rows."""
from pathlib import Path
from statistics import median
import sys
import subprocess
import hashlib
import json
import math
from tokenizers import Tokenizer
from test_window import ROOT,SOURCE,record,prompt,check
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"q4"))
from load_guard import idle_required


def trial(proc,n,mode,rep,expected):
    idle_required()
    payload=record(prompt(n),12)
    print("start",n,mode,rep,"input sha256",hashlib.sha256(payload).hexdigest(),flush=True)
    proc.stdin.write(payload)
    proc.stdin.flush()
    fields=proc.stdout.readline().split()
    check(len(fields)==19 and list(map(int,fields[:3]))==[n,12,n//64+1],"request accounting")
    pre,total,pg,gpu=map(float,fields[3:7])
    ids=list(map(int,fields[7:]))
    check(math.isfinite(total+gpu) and 0<pre<total and 0<pg<gpu,"duration")
    row=dict(n=n,mode=mode,rep=rep,ms=total,prefill_ms=pre,gpu_ms=gpu,prompt_gpu_ms=pg,
             prompt_tps=n*1000/pre,decode_tps=11000/(total-pre),ids=ids)
    print("sample",json.dumps(row,sort_keys=True),flush=True)
    check(expected.setdefault(n,ids)==ids,"output disagreement")
    return row


def main():
    idle_required()
    print("image",ROOT,hashlib.sha256((ROOT/"window").read_bytes()).hexdigest())
    expected={}
    rows=[]
    # A matched warm panel at 4096, then a complete 32K request on each path.
    with subprocess.Popen([ROOT/"window","generate"],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as fast, \
         subprocess.Popen([ROOT/"window","baseline"],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as base:
        engines=[(fast,"tiled"),(base,"vector")]
        for n,reps in [(4096,4),(32768,1)]:
            for rep in range(reps):
                for p,m in engines[::(-1 if rep%2 else 1)]:
                    r=trial(p,n,m,rep,expected)
                    if rep or n==32768:
                        rows.append(r)
        for p,m in engines:
            p.stdin.close()
            check(p.wait(timeout=30)==0,m)
    idle_required()
    t=Tokenizer.from_file(str(SOURCE/"tokenizer.json"))
    for n in expected:
        print("tokens",n,expected[n],repr(t.decode(expected[n])))
        for mode in ("vector","tiled"):
            group=[x for x in rows if x["n"]==n and x["mode"]==mode]
            print(n,mode,"runs",len(group),{k:round(median(x[k] for x in group),3)
                  for k in ("prefill_ms","ms","prompt_tps","decode_tps")})
    print("PASS all IDs match for both projection paths, full 32768 prompt plus 12 outputs")


if __name__=="__main__":
    main()
