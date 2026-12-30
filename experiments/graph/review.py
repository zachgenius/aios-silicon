"""Read retained traces without loading a checkpoint or importing ML libraries."""
from pathlib import Path
import re


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def review():
    lock=Path(__file__).with_name("SHA256SUMS").read_text().splitlines()
    seen=set()
    counts={"encoder":384,"decoder":1519360,"image":2000,"quantized":320000,"vision":20,"exchange":320}
    for key,n in counts.items():
        text=Path(f"results/2026-12-23-graph-{key}.txt").read_text()
        rev=re.search(r"^Source ([a-f0-9]{40})$",text,re.M).group(1)
        require("Clean working tree" in text and text.endswith("Suite exit=0\n"),key)
        require("jobs=3 submissions=3 waits=3" in text and "GPU Apple M3 Max" in text,key)
        require("jobs=3 submissions=0 waits=0" in text and f"PASS {key} native" in text,key)
        seen.update(row for row in lock if " ".join(row.split()) in text)
        rows=re.findall(r"^(cpu|gpu) values (\d+) relative_l2 (\S+) max_abs (\S+) last_ids (.*)$",text,re.M)
        require([r[0] for r in rows]==["cpu","gpu"] and rows[0][-1]==rows[1][-1],key)
        require(all(int(r[1])==n and 0<=float(r[2])<1e-4 for r in rows),key)
        if key=="decoder":
            require(rows[0][-1]=="[12095, 26194]","next tokens")
        dispatch,kernels=re.search(r"^native (\d+) dispatches (\d+) kernels",text,re.M).groups()
        print(key,rev[:10],dispatch,"dispatches",kernels,"kernels",n,"values per backend",
              "worst relative L2",max(float(r[2]) for r in rows))
    require(seen==set(lock),"source hashes")
    print("PASS six input paths and",sum(counts.values()),"compared elements per backend")


if __name__=="__main__":
    review()
