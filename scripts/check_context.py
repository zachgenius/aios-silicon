"""Time first prediction and subsequent feedback on a fixed, full-context history."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import struct
import tempfile

from check_feedback import digest
from check_scale import guest, linux, metadata, require

CPUS=("native","guest","peer")


def cases(capacity):
    require(capacity in (2048,4096,8192),"context benchmark capacity")
    prompt=[1+(i*331+650)%30000 for i in range(capacity-63)]
    return [(prompt[:128],8),(prompt,64),(prompt,64)]


def pack(ids):
    require(len(ids)==64 and all(type(i) is int and 0<=i<2**31 for i in ids),"history")
    return struct.pack("<64I",*ids)


def summarize(rows):
    require(len(rows)==3 and len(rows[0]["ids"])==8,"warmup")
    samples=rows[1:]
    for r in rows:
        require(0<r.get("first",0)<r["ticks"],"missing or invalid split clock")
    pack(samples[0]["ids"])
    require(all(samples[0][k]==samples[1][k] for k in ("ids","checksum")),"unstable replay")
    return dict(ids=samples[0]["ids"],checksum=samples[0]["checksum"],
                ticks=[[r["first"],r["ticks"]] for r in samples])


def verify(record,reference=None):
    cases(record["capacity"])
    size=record.get("ubatch",record["capacity"])
    require(type(size) is int and 32<=size<=record["capacity"] and size%32==0,"peer microbatch")
    clocks=record["ghz"]
    require(len(clocks)==2 and all(0<c<10 for c in clocks) and max(clocks)/min(clocks)<1.005,
            "clock disagreement")
    runs=record["runs"]
    require(list(runs)==list(CPUS[::-1] if reference else CPUS),"order")
    for run in runs.values():
        pack(run["ids"])
        require(len(run["ticks"])==2 and all(type(a) is type(b) is int and 0<a<b for a,b in run["ticks"]),"split ticks")
    require(all(runs["guest"][k]==runs["native"][k] for k in ("ids","checksum")),"guest drift")
    require(record["history"]==hashlib.sha256(pack(runs["native"]["ids"])).hexdigest(),"history drift")
    if reference:
        require(size==reference.get("ubatch",reference["capacity"]) and all(record[k]==reference[k] for k in ("capacity","history","files"))
                and all(runs[name][k]==reference["runs"][name][k] for name in CPUS
                        for k in ("ids","checksum")),"reverse comparison drift")


def times(record,name):
    # Milliseconds to the first prediction, per feedback step, and total inference.
    scale=median(record["ghz"])*1e6
    return [(first/scale,(total-first)/(63*scale),total/scale)
            for first,total in record["runs"][name]["ticks"]]


def measure(pkg,tools,gguf,firmware,reverse,ubatch=None):
    info=metadata(pkg)
    index=json.loads((pkg/"aios.json").read_text())
    require(index["kind"]=="session" and index["isa"]=="avx512f" and info.get("feedback_heads")
            and info["vocab"]>=30000,"requires compiled AVX-512F feedback session")
    panel=cases(info["capacity"])
    size=info["capacity"] if ubatch is None else ubatch
    require(32<=size<=info["capacity"] and size%32==0,"peer microbatch")
    os.environ["AIOS_UBATCH"]=str(size)
    os.environ.pop("AIOS_CONTEXT_POSITIONS",None)
    files={k:digest(pkg/k) for k in ("guest.json","vm/engine.o","vm/disk.img")}
    require(all(v==index["files"][k] for k,v in files.items()),"guest identity")
    files.update(weights=info["files"]["data.bin"],program=info["program"],gguf=digest(gguf),
                 native=digest(tools/"native"),peer=digest(tools/"peer"))
    refs=None if reverse is None else json.loads(reverse.read_text())
    if refs is not None:
        verify(refs)
        require(size==refs.get("ubatch",refs["capacity"]),"changed microbatch")
        require(files==refs["files"],"changed binaries or weights")
    clocks=[]
    runs={}
    for key in (CPUS[::-1] if refs else CPUS):
        if key=="guest":
            rows,_,_=guest(pkg,index["profile"]["memory_mib"],firmware,panel)
        else:
            with tempfile.TemporaryFile() as f:
                if key=="peer":
                    base=refs["runs"] if refs else runs
                    f.write(pack(base["native"]["ids"]))
                    f.seek(0)
                rows,_,ghz=linux(tools/key,gguf if key=="peer" else pkg/"data.bin",
                                 mode="--context",cases=panel,stdin=f)
                clocks.append(ghz)
        runs[key]=summarize(rows)
        print("completed",key,flush=True)
    record=dict(capacity=info["capacity"],ubatch=size,files=files,runs=runs,ghz=clocks,
                history=hashlib.sha256(pack(runs["native"]["ids"])).hexdigest())
    verify(record,refs)
    print(json.dumps(record))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("package","tools","gguf"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--reverse",type=Path)
    parser.add_argument("--ubatch",type=int,help="llama.cpp physical batch, default to capacity")
    parser.add_argument("--firmware",type=Path)
    a=parser.parse_args()
    measure(a.package,a.tools,a.gguf,a.firmware,a.reverse,a.ubatch)
