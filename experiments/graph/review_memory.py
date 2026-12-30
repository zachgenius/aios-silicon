"""Review stored E90 evidence offline. No weights or ML dependencies."""
import json
from pathlib import Path
import re


def require(ok,key):
    if not ok:
        raise ValueError(key)


def read(name):
    text=Path(f"results/2026-12-23-memory-{name}.txt").read_text()
    require("Clean working tree" in text and text.endswith("Suite exit=0\n"),name)
    return text


def review():
    before=read("baseline")
    unit=read("unit")
    require("six invalid plans" in unit and "100 random graphs" in unit and "both native targets" in unit,"unit")
    require("PASS CLI, two-file CPU and Metal deployment" in read("deploy"),"deployment")
    cases=re.findall(r"^baseline (\w+) (\d+) (\d+) (\w+)$",before,re.M)
    require({c[0] for c in cases}=={"decoder","encoder","image","quantized","vision","exchange"}
            and len(cases)==6,"case coverage")
    values=0
    for case,c,m,digest in cases:
        text=read(case)
        old=Path(f"results/2026-12-23-graph-{case}.txt").read_text()
        data=json.loads(re.search(r"^memory (.*)$",text,re.M).group(1))
        size=data["arena_bytes"]
        c,m=int(c),int(m)
        require(f"{c+m} bytes {digest}" in old,"E89 identity")
        require(c==data["original_constant_bytes"] and m==data["original_mutable_bytes"],case)
        stored=data["constant_bytes"]
        work=data["mutable_bytes"]
        require(size==stored+work and 0<data["peak_live_bytes"]<=work<m and 0<stored<=c,case)
        require(work==min(data["candidates"].values())==data["peak_live_bytes"],"placement "+case)
        if case=="decoder":
            require(data["formats"]["bf16"]==310 and stored<c,"BF16")
        elif case=="quantized":
            require(data["formats"]["q8_0"]>0 and stored<c,"Q8")
        else:
            require(stored==c,"unexpected format change")
        for mode in ("cpu","gpu"):
            h=re.search(rf"^observed {case} {mode} ([0-9a-f]{{64}})$",text,re.M).group(1)
            require(f"expected {case} {mode} {h}\n" in before,"control mismatch")
            n,err=re.search(rf"^{mode} values (\d+) relative_l2 (\S+)",text,re.M).groups()
            require(float(err)<1e-4 and f"{mode} values {n} " in old,"source comparison")
            if mode=="cpu":
                values+=int(n)
        require("jobs=3 submissions=3 waits=3" in text and f"PASS {case} native" in text,case)
        print(case,"constants",c,stored,"mutable",m,work,"arena",c+m,size,
              f"saved {100*(1-size/(c+m)):.2f}%")
    require(values==1842084,"count")
    print("PASS all 12 E89 A/B/A fingerprints and",values,"source values per device")


if __name__=="__main__":
    review()
