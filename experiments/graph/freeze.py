"""Freeze per-device controls from the existing E89 deployments (one-time experiment)."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from test_graph import CASES,examples
from ir import check

for case,folder in zip(CASES,sys.argv[1:],strict=True):
    root=Path(folder).resolve()
    check(root.is_relative_to(Path("build/capture").resolve()) and root.parent.name.startswith(case+"-"),
          "use the existing local E89 deployment")
    meta=json.loads((root/"manifest.json").read_bytes())
    trace=Path(f"results/2026-12-23-graph-{case}.txt").read_text()
    check(str(root) in trace and meta["weights_sha256"] in trace,"control identity")
    a,b=(b"".join(s[i["name"]].tobytes() for i in meta["inputs"]) for s in examples(case))
    check(a==(root/"sample.bin").read_bytes(),"sample")
    width=sum(x["bytes"] for x in meta["outputs"])
    weights=(root/"data.bin").stat().st_size
    print("baseline",case,weights,meta["arena_bytes"]-weights,meta["weights_sha256"],flush=True)
    for mode in ("cpu","gpu"):
        result=subprocess.run([root/"run",mode],input=a+b+a,capture_output=True,timeout=300)
        check(result.returncode==0 and len(result.stdout)==3*width and
              result.stdout[:width]==result.stdout[-width:],"failed baseline "+case)
        print("expected",case,mode,hashlib.sha256(result.stdout).hexdigest(),flush=True)
