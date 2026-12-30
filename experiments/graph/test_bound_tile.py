"""E292–293. Recompile for a different prompt width, then test the tradeoff."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from test_binding import deployment,run
from test_window import prompt,record
from ir import check


def check_tile():
    original,meta=deployment("decoder")
    here=Path(__file__).resolve().parent
    root=Path(tempfile.mkdtemp(dir="build/isa",prefix="narrow-")).resolve()/"image"
    subprocess.run([sys.executable,"-B",here/"binding.py","models/qwen3",root,"--tile","64"],check=True,
                   env=dict(os.environ,HF_HUB_OFFLINE="1"),timeout=300)
    other=json.loads((root/"manifest.json").read_text())
    check(other["weights_sha256"]==meta["weights_sha256"] and other["binding"]["tile"]==64 and
          other["binding"]["links"]==meta["binding"]["links"],"layout identity")
    for cases,k in (([513,31,32,63,64,65,66,95,96,127,128,129,191,192,193,255,256,257,287,288,512,513],4),([4096],32)):
        wire=b"".join(record(prompt(n),k) for n in cases)
        print(cases,k,hashlib.sha256(wire).hexdigest())
        scores=run(root,"scores",wire)
        check(scores==run(original,"scores",wire) and len(scores)==len(cases)*k*151936*4,"score drift")
        print("PASS score bytes",len(scores),hashlib.sha256(scores).hexdigest())
        if len(cases)>1:
            state=run(root,"state",wire)
            check(state==run(original,"state",wire),"KV drift")
            print("PASS state bytes",len(state),hashlib.sha256(state).hexdigest())
    for model in (original,root):
        cmd=[sys.executable,"-B",here/"generate.py",model,"models/qwen3/tokenizer.json",
             "The capital of Italy is","--mode","window","--tokens","12"]
        plain=subprocess.check_output(cmd,timeout=45).strip()
        stopped=subprocess.check_output([*cmd,"--eos","13"],timeout=45).strip()
        print("client",plain,stopped)
        check(plain.startswith(b"Rome.") and stopped==b"Rome","text EOS")
    for missing in ("append.archive","one.archive","many.archive"):
        with tempfile.TemporaryDirectory(dir="build/isa") as d:
            for f in root.iterdir():
                if f.name!=missing and (f.name in ("window","data.bin") or f.suffix in (".archive",".metallib")):
                    (Path(d)/f.name).hardlink_to(f)
            p=subprocess.run([Path(d)/"window","generate"],input=record([1],2),capture_output=True,timeout=30)
            check(p.returncode==1 and not p.stdout and
                  (b"missing archive" in p.stderr or b"strict failure" in p.stderr),"missing archive "+missing)
            print("rejected",missing)
    Path("build/isa/bound64").write_text(str(root)+"\n")
    print("PASS CLI build, complete rows, active state, EOS and missing archives")


def measure():
    from test_cached_window import images
    from tiles import bench,worker
    root,_=deployment("decoder")
    narrow=Path(Path("build/isa/bound64").read_text().strip())
    _,control=images()
    workers={"direct":worker(control),"bound":([root/"window","generate"],dict(os.environ)),
             "bound64":([narrow/"window","generate"],dict(os.environ))}
    check("AIOS_CHECK_CACHE" not in os.environ,"diagnostic timing")
    lengths=(64,512,4096)
    times=bench(workers,[prompt(n) for n in lengths],32,iterations=6,pause=.15)
    import numpy as np
    for n in lengths:
        x=np.array(times[n,"bound64"])[:,:3]
        for m in ("direct","bound"):
            y=np.array(times[n,m])[:,:3]
            print(n,"bound64 vs",m,"first decode wall ratio",*np.median(x/y,axis=0).round(4),
                  "saved ms",*np.median(y-x,axis=0).round(3),"wins",*(x<y).sum(axis=0))
    print("PASS paired width comparison")


if __name__=="__main__":{"binding_tile":check_tile,"binding_width":measure}[sys.argv[1]]()
