"""Compare deployed step and uncached full-prefix programs via native pipes."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
from statistics import median
import struct
import subprocess
import sys
from tempfile import mkdtemp
from time import perf_counter

import numpy as np
from tokenizers import Tokenizer
from compiler import export
from ir import check

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"q4"))
from load_guard import idle_required

SOURCE=Path("models/qwen3")
ROW=151936*4


def prepare(root,n,step=False):
    image=root/("step" if step else f"full-{n}")
    export(SOURCE,{"input_ids":np.ones((1,n),dtype=np.int64)},"auto",image,
           context=8 if step else None)
    return image


def send(p,body,rows):
    p.stdin.write(body)
    p.stdin.flush()
    data=p.stdout.read(rows*ROW)
    check(len(data)==rows*ROW,"truncated response")
    return np.frombuffer(data,dtype="<f4")[-151936:]


def request(procs,ids,cached):
    prefix=ids.copy()
    scores=[]
    start=perf_counter()
    for j in range(4):
        if cached:
            if not j:
                for k,token in enumerate(ids):
                    row=send(procs[0],struct.pack("<IIq",0,int(k==0),token),1)
            else:
                row=send(procs[0],struct.pack("<IIq",0,0,-1),1)
        else:
            row=send(procs[len(prefix)],struct.pack("<"+"q"*len(prefix),*prefix),len(prefix))
        prefix.append(int(row.argmax()))
        scores.append(row)
        if not j:
            first=perf_counter()
    end=perf_counter()
    return dict(first_ms=(first-start)*1e3,decode_ms=(end-first)*1e3,total_ms=(end-start)*1e3,
                ids=prefix[len(ids):]),scores


def main():
    idle_required()
    check(len(sys.argv)<=3,"usage: perf_prefix.py [step-image [existing-prefix-directory]]")
    reuse=len(sys.argv)==3
    root=Path(sys.argv[2]) if reuse else Path(mkdtemp(dir="build/capture",prefix="prefix-"))
    print("deployments",root)
    step=Path(sys.argv[1]) if len(sys.argv)>=2 else prepare(root,1,True)
    meta=json.loads((step/"manifest.json").read_text())
    check(meta["step"]["capacity"]==8 and meta["outputs"][0]["bytes"]==ROW,"step configuration")
    print("step",step,hashlib.sha256((step/"run").read_bytes()).hexdigest(),meta["weights_sha256"])
    images={0:step}
    for n in range(5,9):
        idle_required()
        images[n]=root/f"full-{n}" if reuse else prepare(root,n)
        print("full",n,hashlib.sha256((images[n]/"run").read_bytes()).hexdigest(),
              json.loads((images[n]/"manifest.json").read_text())["weights_sha256"])
    tok=Tokenizer.from_file(str(SOURCE/"tokenizer.json"))
    prompts=[tok.encode("The capital of "+place+" is").ids for place in ("France","Japan")]
    check(all(len(p)==5 for p in prompts),"prompt length")
    rows={False:[],True:[]}
    with ExitStack() as stack:
        procs={k:stack.enter_context(subprocess.Popen([image/"run","gpu"],stdin=subprocess.PIPE,
                                                      stdout=subprocess.PIPE)) for k,image in images.items()}
        for i in range(8):
            idle_required()
            pair=[]
            for cached in ((False,True) if i%4 in (0,3) else (True,False)):
                row,scores=request(procs,prompts[i%2],cached)
                pair.append((row["ids"],scores))
                if i>=2:
                    rows[cached].append(row)
                    print("prefix",i-2,"cached",cached,json.dumps(row),flush=True)
            check(pair[0][0]==pair[1][0],"different greedy IDs")
            err=max(float(np.linalg.norm(x-y)/np.linalg.norm(x)) for x,y in zip(pair[0][1],pair[1][1]))
            check(err<1e-4,"logit drift")
            print("paired relative L2",err)
        for p in procs.values():
            p.stdin.close()
            check(p.wait(timeout=10)==0,"exit")
    idle_required()
    for cached,group in rows.items():
        print("cached",cached,"first_ms",median(r["first_ms"] for r in group),
              "decode_tps",median(3000/r["decode_ms"] for r in group),
              "request_ms",median(r["total_ms"] for r in group))
    print("PASS paired full-prefix vs cached generation")


if __name__=="__main__":
    main()
