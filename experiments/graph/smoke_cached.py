"""E287. Check text entry points and failure on absent replay components."""
from pathlib import Path
import hashlib
import subprocess
import sys
import tempfile

from ir import check


def main():
    short=Path(Path("build/capture/cached-replay").read_text().strip())
    long=Path(Path("build/isa/chained-window").read_text().strip())
    ref=None
    for root,mode in ((short,"replay"),(long/"dense","window"),(long/"dense","chain"),(long/"packed","chain")):
        binary=root/("run" if mode=="replay" else "window")
        raw=binary.read_bytes()
        libs=subprocess.check_output(["otool","-L",binary]).lower()
        check(not any(x in libs for x in (b"libtorch",b"libpython",b"onnxruntime",b"coreml",b"mlx.",
                                           b"accelerate.framework")),"runtime dependencies")
        check(b"newLibraryWithSource:" not in raw and b"kernel void " not in raw,"runtime source")
        cmd=[sys.executable,"experiments/graph/generate.py",root,"models/qwen3/tokenizer.json",
             "The capital of Italy is","--tokens","12","--mode",mode]
        p=subprocess.run(cmd,capture_output=True,timeout=45)
        check(p.returncode==0 and b"Rome" in p.stdout,p.stderr.decode()[-400:])
        if ref is None:ref=p.stdout
        check(ref==p.stdout,"different text")
        print(root.name,mode,hashlib.sha256(raw).hexdigest(),p.stdout.decode().strip())
        if mode=="chain":
            check(b"submissions=1 " in p.stderr and b"prefill_ms" not in p.stderr,"chain reporting")
    for omit in ("prefill0.archive","choose.archive","advance.archive"):
        with tempfile.TemporaryDirectory(dir="build/capture") as d:
            for f in short.iterdir():
                if f.name!=omit and (f.name in ("run","data.bin") or f.suffix in (".archive",".metallib")):
                    (Path(d)/f.name).hardlink_to(f)
            p=subprocess.run([Path(d)/"run","replay"],input=b"",capture_output=True,timeout=30)
            check(p.returncode==1 and (b"missing archive" in p.stderr or b"strict failure" in p.stderr) and not p.stdout,p.stderr.decode()[-240:])
            print("rejected missing",omit)
    print("PASS strict replay controls, native libraries, matching text and chain reporting")


if __name__=="__main__":main()
