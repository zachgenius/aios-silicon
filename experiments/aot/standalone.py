"""Exercise the deployment with no source tree or compiler in its working directory."""
from pathlib import Path
import shutil
import subprocess
import tempfile

src=Path("build/aot/qwen")
files=("run","tokenizer.json","weights.bf16","qwen.metallib","qwen.archive","LICENSE")
with tempfile.TemporaryDirectory(prefix="aios-generated-") as temp:
    dst=Path(temp)
    for name in files:
        shutil.copy2(src/name,dst/name)

    def run(*args,error=None):
        p=subprocess.run(["./run",*args],cwd=dst,capture_output=True,text=True,timeout=120)
        if error:
            if p.returncode!=1 or p.stdout or error not in p.stderr:
                raise AssertionError(p)
        elif (p.returncode or "archive_hits=10 ops=259 prefix=254" not in p.stderr or
              "submissions=1 waits=1" not in p.stderr or not p.stdout.startswith(" Paris")):
            raise AssertionError(p)

    case=("--raw","The capital of France is","4")
    run(*case)
    for bad in ("0","65","1x","-1"):
        run("--raw","test",bad,error="invalid limit" if bad in ("1x","-1") else "128 total")
    run("--raw"," hello"*128,"1",error="128 total")
    run("--chat","<|im_start|>","1",error="reserved token")
    with (dst/"weights.bf16").open("r+b") as f:
        first=f.read(1)[0]
        f.seek(0)
        f.write(bytes([first^1]))
    run(*case,error="SHA256 mismatch")
    (dst/"qwen.archive").write_bytes(b"bad")
    run(*case,error="invalid archive")
    print("PASS six standalone files, one submission, invalid requests, damaged weight and archive")
