"""Offline checks on recorded E91 device runs. Uses only the standard library."""
from pathlib import Path
import re
import json


def require(ok,message):
    if not ok:
        raise ValueError(message)


def trace(case):
    rows=Path(f"results/2026-12-23-step-{case}.txt").read_text()
    require("Clean working tree" in rows and rows.endswith("Suite exit=0\n"),case)
    return rows


def review():
    pins=Path(__file__).with_name("SHA256SUMS").read_text().splitlines()
    total=0
    worst=0
    for case,vocab,slots,fmt in (("decoder",151936,56,"bf16"),("quantized",32000,12,"q8_0")):
        text=trace(case)
        require("PASS two-position source preflight" in text,"preflight")
        for digest,file in map(str.split,pins):
            if file.startswith("models/qwen3/" if case=="decoder" else "models/graphs/gguf/"):
                require(f"{digest} {file}\n" in text,"fixture")
        mem=json.loads(re.search(r"^memory (.*)$",text,re.M).group(1))
        require(mem["state_bytes"]==2*mem["state_stride"] and mem["formats"][fmt]>0 and
                mem["arena_bytes"]==mem["constant_bytes"]+mem["mutable_bytes"]+mem["state_bytes"],
                "state accounting")
        require(f'persistent tensors {slots} state bytes {mem["state_bytes"]}' in text,"state count")
        require(f"PASS {case} cached steps vs uncached source" in text and
                "jobs=29 submissions=29 waits=29" in text and "GPU Apple M3 Max" in text,"native")
        for mode in ("cpu","gpu"):
            row=re.search(rf"^{mode} steps 29 prefixes 15 values (\d+) max_relative_l2 (\S+) "
                          r"max_abs (\S+) replays 14 digest [a-f0-9]{64}$",text,re.M)
            n,err,delta=row.groups()
            require(int(n)==29*vocab and 0<=float(err)<1e-4 and 0<=float(delta)<1e-2,"logits")
            if case=="quantized":
                require(f"PASS {mode} 10 invalid requests and limits" in text,"rejections")
            worst=max(worst,float(err))
        total+=29*vocab
        print(case,"state per stream",mem["state_stride"],"bytes","scores per backend",29*vocab)
    require("PASS single-row write" in trace("unit"),"unit")
    require("PASS CLI, two-file CPU and Metal deployment" in trace("deploy"),"stateless")
    require("PASS 100 random graphs" in trace("memory"),"layout")
    print("PASS",total,"score comparisons per backend including replays, worst relative L2",worst)


if __name__=="__main__":
    review()
