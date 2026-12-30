"""Time the old and candidate UEFI images around the same tuned CPU peer."""
import argparse
import json
from pathlib import Path

from check_context import cases, digest, guest, metadata, require, verify

PANEL=[(128,8),(1025,2),(1056,1),(1985,64),(4033,64),(8129,64),(128,8)]


def package(pkg):
    info=metadata(pkg)
    index=json.loads((pkg/"aios.json").read_text())
    require(index["kind"]=="session" and info.get("feedback_heads")
            and index["isa"]=="avx512f","incompatible package")
    files={k:digest(pkg/k) for k in ("guest.json","vm/engine.o","vm/disk.img")}
    require(all(v==index["files"][k] for k,v in files.items()),"guest identity")
    return info,index["profile"]["memory_mib"],files


def measure(pkg,ref):
    info,memory,files=package(pkg)
    old=json.loads(ref.read_text())
    verify(old)
    cap=info["capacity"]
    require(cap==old["capacity"] and info["files"]["data.bin"]==old["files"]["weights"],
            "reference mismatch")
    prefix=cases(cap)[1][0]
    panel=[(n,k) for n,k in PANEL if n+k-1<=cap]
    rows,_,_=guest(pkg,memory,None,[(prefix[:n],k) for n,k in panel])
    for row,(_,limit) in zip(rows,panel,strict=True):
        require(len(row["ids"])==limit and 0<row["first"]<=row["ticks"],"invalid split")
    for key in ("ids","checksum"):
        require(rows[0][key]==rows[-1][key] and rows[-2][key]==old["runs"]["guest"][key],
                "replay or reference drift")
    print(json.dumps(dict(files=files,program=info["program"],weights=info["files"]["data.bin"],
                          cases=panel,rows=rows)))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("pkg",type=Path)
    cli.add_argument("ref",type=Path)
    args=cli.parse_args()
    measure(args.pkg,args.ref)
