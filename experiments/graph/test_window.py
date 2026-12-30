"""Verify full-vocabulary rows, state reuse and boundaries for dense contexts."""
from pathlib import Path
import hashlib
import json
import struct
import subprocess
import sys
import numpy as np
from tokenizers import Tokenizer
from ir import check

ROOT=Path("build/capture/e104")
SOURCE=Path("models/qwen3")


def prompt(n):
    t=Tokenizer.from_file(str(SOURCE/"tokenizer.json"))
    # Fixed, reproducible workload. Exact token count is checked after assembly.
    text="".join(f"Entry {j} records {j*17%211} tickets for the train from Rome to Paris.\n"
                 for j in range(n//10+10))
    suffix=t.encode("The capital of Italy is").ids
    ids=t.encode(text).ids[:n-len(suffix)]+suffix
    check(len(ids)==n,"prompt size")
    return ids


def record(ids,count):
    return struct.pack("<"+"I"*(len(ids)+2),len(ids),count,*ids)


def invoke(image,mode,payload):
    p=subprocess.run([image/"window",mode],input=payload,stdout=subprocess.PIPE,timeout=600,check=True)
    return p.stdout


def verify(image):
    import torch
    from capture import load
    torch.set_num_threads(4)
    for line in Path(__file__).with_name("SHA256SUMS").read_text().splitlines():
        sha,file=line.split()
        if Path(file).parent==SOURCE:
            with open(file,"rb") as f:
                check(hashlib.file_digest(f,"sha256").hexdigest()==sha,"fixture")
            print(file,sha)
    model=load(SOURCE,"auto")
    count=4
    meta=json.loads((image/"manifest.json").read_text())
    tile=meta["prefill"]["width"]
    tail_min=meta.get("window",{}).get("tail_min") or tile
    sizes=[1024,5,64,65,128,513,576,5,1024]
    if tile>64:
        sizes=[1024,5,31,32,33,tile-1,tile,tile+1,511,512,513,576,5,1024]
    tests=[prompt(n) for n in sizes]
    payload=b"".join(record(ids,count) for ids in tests)
    truth=None
    for mode in ("scores","baseline-scores"):
        raw=invoke(image,mode,payload)
        rows=np.frombuffer(raw,"<f4").reshape(len(tests),count,model.config.vocab_size)
        check(np.isfinite(rows).all() and np.array_equal(rows[0],rows[-1])
              and np.array_equal(rows[1],rows[-2]),"stale state or nonfinite scores")
        if truth is None:
            truth=[]
            with torch.no_grad():
                for p,r in zip(tests,rows):
                    ids=p+r.argmax(1)[:-1].tolist()
                    out=model(input_ids=torch.tensor([ids]),use_cache=False,logits_to_keep=count)
                    truth.append(out.logits[0].numpy())
            truth=np.array(truth)
        for n,r,t in zip(sizes,rows,truth):
            err=(np.linalg.norm(r-t,axis=1)/np.linalg.norm(t,axis=1)).max()
            print(mode,n,"max relative L2",float(err),"greedy",r.argmax(1).tolist(),
                  "source",t.argmax(1).tolist())
            check(err<1e-4 and np.array_equal(r.argmax(1),t.argmax(1)),"uncached score mismatch")
    for mode in ("generate","baseline"):
        lines=invoke(image,mode,payload).splitlines()
        check(len(lines)==len(tests),"replies")
        for n,t,line in zip(sizes,truth,lines):
            col=line.split()
            tail=1 if mode=="generate" and n%tile>=tail_min else n%tile
            check(list(map(int,col[:3]))==[n,count,n//tile+tail+1]
                  and list(map(int,col[7:]))==t.argmax(1).tolist(),"GPU feedback")
    for data in [b"x",struct.pack("<II",32769,1),struct.pack("<II",0,1),record([0],65),
                 record([0],0),record([1],2)[:-1],record([model.config.vocab_size],1)]:
        p=subprocess.run([image/"window","generate"],input=data,capture_output=True)
        check(p.returncode==1 and not p.stdout,"malformed request accepted")
    print("PASS",len(tests)*count,"source rows per projection, cross-tile, partial tile, split reduction, reset, feedback and 7 invalid records")


if __name__=="__main__":
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT)
