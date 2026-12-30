"""E336. Full 64-position requests. Count logical projection operands separately."""
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
import struct
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from hybrid_replay import ROOT, EXE, run, check

# Frozen from the E336 independent uncached reference check.
GOLD = [
    ([727,73111,1393,1590,198,257],"6413242060b892d83c267eeb353c63132d6462621a3dab5cd87dcadd64e51436"),
    ([760,1118,4097,9944,4947,513],"3bed5601d399409be58d659e2c696a26774afd3184e22d819d0826c83bf51ec7")]


def weights():
    meta = json.loads((ROOT/"manifest.json").read_text())
    slots = json.loads((ROOT/"memory.json").read_text())["slots"]
    constants = {v["offset"]:v for v in slots if v["offset"]<meta["memory"]["constant_bytes"]}
    check(meta["optimization"]=="resident replay" and meta["operators"].count("linear")==1,
          "expected vector-only projection lowering")
    # The vector-only replay build reserves SIMD kernels for BF16 matrices.
    source = (ROOT/"graph.inc").read_text().split("constexpr Call calls[]={",1)[1].split("};",1)[0]
    calls = re.findall(r"\{(\d+),(\d+),(\d+),(\d+),\{([\d,]+)\}\}",source)
    check(len(calls)==meta["dispatches"],"schedule length")
    sizes = []
    for kernel,n,count,threads,offsets in calls:
        if int(kernel) in meta["simd_kernels"]:
            weight = constants[int(offsets.split(",")[1])]
            check(weight["storage"]=="bf16" and int(threads)==32*int(n),"projection")
            sizes.append(weight["bytes"])
    check(int(calls[-1][0]) in meta["simd_kernels"] and int(calls[-1][1])==248320,"vocab projection")
    print("logical BF16 projection bytes per position",sum(sizes),"calls",len(sizes),
          "of which vocabulary",sizes[-1],"dispatches",len(calls))


def main():
    check(sys.flags.no_site and sys.flags.isolated,"use python3 -I -S")
    print("host",sha256(EXE.read_bytes()).hexdigest())
    weights()
    rows = [(GOLD[0][0],59,64,0xffffffff)]
    for rep in range(4):
        for ids,_ in GOLD:
            rows.extend((ids,n,64,0xffffffff) for n in ([1,59] if rep%2==0 else [59,1]))
    times = {1:[],59:[]}
    answers = {}
    digests = {tuple(k):h for k,h in GOLD}
    for i,((ids,n,_,_),(out,ms,gpu)) in enumerate(zip(rows,run(rows),strict=True)):
        if n==59:
            check(sha256(struct.pack("<59I",*out)).hexdigest()==digests[tuple(ids)],
                  "transcript")
        check(answers.setdefault(tuple(ids),out[0])==out[0],"first selection")
        print("trial" if i else "warmup",i,n,ms,gpu)
        if i:
            times[n].append(ms)
    delta = [b-a for a,b in zip(times[1],times[59],strict=True)]
    check(min(delta)>0,"timing pair")
    print("first/full median ms",median(times[1]),median(times[59]),"full range",min(times[59]),max(times[59]),
          "marginal tok/s",58000/median(delta),"end-to-end output tok/s",59000/median(times[59]))
    print("PASS 8 exact transcripts and 8 first-token controls, one warmup excluded")


if __name__=="__main__":
    main()
