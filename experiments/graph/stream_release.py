"""Export an offline generator with the original or optional two-pass selector."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from stream_build import build
from stream_check import validate
from reason import digest,verify
from ir import check


def release(image,compiler,gpu,dst,*,decode=False):
    if decode:
        from decode_meter import verify_stream
        verify_stream(gpu)
    verify(image)
    meta = json.loads((image/"acceptance.json").read_text())
    for name,sha in meta["source"].items():
        check(digest(Path("models/qwen3")/name)==sha,"original checkpoint "+name)
    with TemporaryDirectory(dir=dst.parent) as tmp:
        stage = Path(tmp).resolve()/"compiled"
        build(image,compiler,stage,16,4,gpu,True,1,parallel=decode,group=32 if decode else 0)
        dst.mkdir()
        for p in stage.iterdir():
            if p.name=="data.bin":
                os.link(p.resolve(),dst/p.name)
            elif p.suffix in (".archive",".metallib") or p.name=="window":
                shutil.copy2(p,dst/p.name)
    here = Path(__file__).resolve().parent
    for name in ("comparison.py","generation.py"):
        shutil.copy2(here.parent/"runtime"/name,dst/name)
    shutil.copy2(here/"stream_client.py",dst/"generate.py")
    shutil.copy2(image/"tokenizer.json",dst/"tokenizer.json")
    libs = subprocess.check_output(["otool","-L",dst/"window"],text=True)
    print(libs)
    check("Metal.framework" in libs and not any(x in libs.lower() for x in
          ("torch","mlx.","llama","ggml","coreml","accelerate")),"dependency")
    if decode:
        from decode_meter import meter
        with TemporaryDirectory(dir=dst.parent) as tmp:
            test=meter(image,compiler,gpu,Path(tmp).resolve()/"test",selected=dst)
            subprocess.run([test,"guard"],input=(128).to_bytes(4,"little")+bytes(512),
                           check=True,timeout=60)
    validate(image,dst/"window")
    files = {p.name:digest(p) for p in dst.iterdir()}
    check(files["data.bin"]=="95600532eac7bc7ab28792af4272f00d784b6ef5cb1a0065511b2cf8f338e073","permutation")
    index = dst/"stream.json"
    config=dict(files=files,source=meta["source"],tile=16,head=1,outputs=4)
    if decode:
        config.update(vector_threads=32,selection="two-pass")
    index.write_text(json.dumps(config,
                                indent=2,sort_keys=True)+"\n")
    run = subprocess.run([sys.executable,"-B",dst/"generate.py","--tokens","12"],cwd="/",
                         input="The capital of Italy is\nOnce upon a time\nThe capital of Italy is\n",
                         text=True,capture_output=True,check=True,timeout=120)
    a,b,c = map(json.loads,run.stdout.splitlines())
    check(a==c and a!=b and a["text"].strip().startswith("Rome"),"text isolation")
    print("client",a,b,run.stderr[-450:])
    print("PASS export",dst,"sha256",digest(index),"files",len(files),
          "bytes",sum(p.stat().st_size for p in dst.iterdir()),
          "shared",os.path.samefile(gpu/"data.bin",dst/"data.bin"))


if __name__=="__main__":
    check(len(sys.argv)==5 or (len(sys.argv)==6 and sys.argv[-1]=="--decode"),"arguments")
    release(*(Path(x).resolve() for x in sys.argv[1:5]),decode=len(sys.argv)==6)
