"""Compare a single-drive VM to frozen two-drive evidence on a trusted host."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"experiments"/p) for p in ("freestanding","baremetal")]
from compare import require
from machine_image import inspect
from session_vm import command, Session, NONE


def review(path, text, seed):
    info = inspect(path)
    meta = info["model"]
    with np.load(text, allow_pickle=False) as z:
        require(json.loads(z["source"].item())==meta["source"],"text source")
        a = z["ids"][:7].tolist()
        b = z["ids"][1:8].tolist()
        expected = z["generated"].tolist()
    with np.load(seed, allow_pickle=False) as z:
        require(json.loads(z["source"].item())==meta["source"],"seed source")
        ids = z["ids"].tolist()
        lengths = z["lengths"].tolist()
        gold = z["logits"].argmax(1).tolist()
    require(len(ids)==meta["capacity"]==max(lengths) and len(expected)==8,"control panel")
    cmd = command(path,None,4,accel="kvm",cpu="host",memory_mib=info["profile"]["memory_mib"])
    require(sum("virtio-blk-pci" in v for v in cmd)==1,"extra disk")
    with Session(cmd) as vm:
        vm.start(4)
        first = vm.request(a,8)
        require(first["ids"]==expected,"text continuation")
        vm.request(b,8)
        require(vm.request(a,8,expected[0])["ids"]==expected[:1],"EOS")
        vm.request(ids,1,cancel=True)
        bad = vm.send(" ".join(map(str,[len(ids),2,NONE,*ids])))
        require(b"AIOS REJECT 1" in bad and b"AIOS IDS" not in bad,"overflow")
        sums = []
        for n,token in reversed(list(zip(lengths,gold,strict=True))):
            row = vm.request(ids[:n],1)
            require(row["ids"]==[token],"next token")
            sums.append(row["checksum"])
        after = vm.request(a,8)
        vm.finish()
    with Session(cmd) as vm:
        vm.start(4)
        cold = vm.request(a,8)
        vm.finish()
    require(all(r["ids"]==expected and r["checksum"]==first["checksum"] for r in (cold,after)),
            "fresh boot or isolation")
    print(json.dumps(dict(engine=info["engine"],efi=info["efi"],disk=info["disk"],
        program=meta["program"],weights=meta["files"]["data.bin"],arena=info["arena"],
        generated=expected,checksum=first["checksum"],checksums=sums,boots=2,drives=1,
        eos=True,cancel=True,overflow_rejected=True,replay=True),sort_keys=True))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    for arg in ("image","text","seed"):
        cli.add_argument(arg,type=Path)
    args = cli.parse_args()
    review(args.image,args.text,args.seed)
