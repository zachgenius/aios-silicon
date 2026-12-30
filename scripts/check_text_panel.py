"""Run two guest schedules around a matched-history peer using held-out text IDs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

from check_context import cases, digest, guest, linux, pack, require, summarize
from check_long_pair import package


def prompt(ids,cap,vocab):
    n=len(cases(cap)[1][0])
    require(len(ids)==cap and all(type(i) is int and 0<=i<vocab for i in ids),"text IDs")
    return [(ids[:128],8),(ids[:n],64),(ids[:n],64)],struct.pack(f"<{n}I",*ids[:n])


def measure(base,tile,fixture,tool,gguf,ubatch):
    import numpy as np
    a,m,files=package(base)
    b,m2,other=package(tile)
    require(m==m2 and not a.get("kv_tile") and b.get("kv_tile")==64
            and all(a[k]==b[k] for k in ("capacity","source","vocab","files")),"guest pair")
    cap=a["capacity"]
    require(32<=ubatch<=cap and ubatch%32==0,"microbatch")
    with np.load(fixture,allow_pickle=False) as f:
        require(json.loads(f["source"].item())==a["source"],"source mismatch")
        panel,raw=prompt(f["ids"].tolist(),cap,a["vocab"])
    rows={}
    for key in ("a","b","peer","b2","a2"):
        if key=="peer":
            history=pack(rows["a"]["ids"])
            with tempfile.TemporaryFile() as stream:
                stream.write(raw+history)
                stream.seek(0)
                os.environ.pop("AIOS_TEXT_LENGTH",None)
                os.environ.update(AIOS_UBATCH=str(ubatch),AIOS_CONTEXT_POSITIONS=str(cap),
                                  AIOS_CONTEXT_CAPACITY=str(cap))
                output,_,ghz=linux(tool,gguf,mode="--context",cases=panel,stdin=stream)
            peer=summarize(output)
        else:
            output,_,_=guest(base if key[0]=="a" else tile,m,None,panel[:2])
            require(len(output[0]["ids"])==8 and len(output[1]["ids"])==64
                    and 0<output[1]["first"]<output[1]["ticks"],"guest split")
            rows[key]=output[1]
            require(all(rows[key][k]==rows["a"][k] for k in ("ids","checksum")),"guest drift")
        print("completed",key,flush=True)
    print(json.dumps(dict(capacity=cap,prompt=hashlib.sha256(raw).hexdigest(),ubatch=ubatch,
                          history=hashlib.sha256(history).hexdigest(),peer=digest(tool),
                          engines=[f["vm/engine.o"] for f in (files,other)],gguf=digest(gguf),
                          rows=rows,run=peer,ghz=ghz)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("base","tile","fixture","tool","gguf"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--ubatch",type=int,default=2048)
    measure(**vars(parser.parse_args()))
