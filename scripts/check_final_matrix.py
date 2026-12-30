"""E749. Time document prefixes and 63 feedback steps across two fresh boots."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

from check_context import digest, guest, linux, pack, require, summarize
from check_long_pair import package
from check_text_panel import prompt


def measure(pkg,fixture,tool,gguf,ubatch):
    import numpy as np
    info,memory,files=package(pkg)
    cap=info["capacity"]
    require(info.get("kv_policy")=="auto" and 32<=ubatch<=cap and ubatch%32==0,"policy or batch")
    with np.load(fixture,allow_pickle=False) as f:
        require(json.loads(f["source"].item())==info["source"],"different model")
        ids=f["ids"].tolist()
        prompt(ids,cap,info["vocab"])
    lengths=[32,512,cap-63]
    def cases(n):
        return [(ids[:min(n,128)],8),(ids[:n],64)]
    def boot(order):
        rows,_,_=guest(pkg,memory,None,[c for n in order for c in cases(n)])
        return dict(zip(order,rows[1::2],strict=True))
    first=boot(lengths)
    print("completed guest",flush=True)
    records=[]
    for n in lengths:
        history=pack(first[n]["ids"])
        raw=struct.pack(f"<{n}I",*ids[:n])
        os.environ.update(AIOS_UBATCH=str(ubatch),AIOS_CONTEXT_POSITIONS=str(cap),
                          AIOS_CONTEXT_CAPACITY=str(cap),AIOS_TEXT_LENGTH=str(n))
        warm,trial=cases(n)
        with tempfile.TemporaryFile() as stream:
            stream.write(raw+history)
            stream.seek(0)
            rows,_,ghz=linux(tool,gguf,mode="--context",cases=[warm,trial,trial],stdin=stream)
        records.append(dict(n=n,prompt=hashlib.sha256(raw).hexdigest(),ghz=ghz,peer=summarize(rows)))
        print("completed peer",n,flush=True)
    second=boot(lengths[::-1])
    for record in records:
        n=record["n"]
        require(all(first[n][k]==second[n][k] for k in ("ids","checksum")) and
                all(0<r["first"]<r["ticks"] for r in (first[n],second[n])),"guest drift")
        record["guest"]=[first[n],second[n]]
    print(json.dumps(dict(capacity=cap,ubatch=ubatch,files=files,program=info["program"],
                          weights=info["files"]["data.bin"],kv_tile=info.get("kv_tile",0),
                          gguf=digest(gguf),peer=digest(tool),records=records)))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    for k in ("pkg","fixture","tool","gguf"):
        cli.add_argument(k,type=Path)
    cli.add_argument("ubatch",type=int)
    measure(**vars(cli.parse_args()))
