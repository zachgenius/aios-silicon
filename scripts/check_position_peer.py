"""Remeasure the pinned v0.10 external CPU control without starting a VM."""
import argparse
import hashlib
import json
from pathlib import Path

from check_scale import CASES, TRIALS, linux, require


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def measure(peer,gguf):
    ref = Path(__file__).resolve().parents[1]/"results"/"2026-12-29-e685-691.json"
    record = json.loads(ref.read_text())
    binary = digest(peer)
    require(peer.name=="peer" and binary==record["protocol"]["peer_sha256"],"unexpected peer")
    weights = digest(gguf)
    matches = [m["timings"][0][0] for m in record["models"] if m["timings"][0][0]["gguf"]==weights]
    require(len(matches)==1,"different model")
    ids = matches[0]["ids"]
    require(CASES[-1][1]==1 and len(CASES[-1][0])==2048 and ids["native"][-1]==ids["peer"][-1],
            "unmatched target case")
    runs,_,ghz = linux(peer,gguf)
    require(len(runs)==len(TRIALS) and all(r["ticks"]>0 and r["ids"]==ids["peer"][j%len(CASES)]
                                           for j,r in enumerate(runs)), "peer response drift")
    samples = [r["ticks"] for r in runs[2*len(CASES)-1::len(CASES)]]
    print(json.dumps(dict(peer_sha256=binary,gguf=weights,tsc_ghz=ghz,ticks=samples,ids=ids["peer"][-1])))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("peer",type=Path)
    parser.add_argument("gguf",type=Path)
    args = parser.parse_args()
    measure(args.peer,args.gguf)
