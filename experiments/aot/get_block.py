"""Read exact byte ranges of public pinned safetensors. No repository code executed."""
import concurrent.futures
import json
import hashlib
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT=Path("models/qwen4-original")
REV="c93e56b88723044caa5fb44d752795e41f7a0cc8"
URL=f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{REV}/"
PREFIX="model.language_model.layers.0."


def retrieve(name,begin,length):
    end=begin+length-1
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        f=Path(tmp)/"body"
        h=Path(tmp)/"headers"
        subprocess.run(["curl","-fsSL","--retry","3","--max-time","180","--max-filesize",str(max(length,32768)),
                        "--range",f"{begin}-{end}","-D",str(h),"-o",str(f),URL+name],check=True)
        if f.stat().st_size!=length or f"content-range: bytes {begin}-{end}/" not in h.read_text().lower():
            raise ValueError(f"bad range {name} {begin} {end}")
        return f.read_bytes()


def fetch(name):
    head=ROOT/"headers"/(name+".header")
    if not head.exists():
        buf=retrieve(name,0,131072)
        n=8+struct.unpack_from("<Q",buf)[0]
        if n>len(buf):
            raise ValueError("header length")
        head.write_bytes(buf[:n])
    data=head.read_bytes()
    info=json.loads(Path(__file__).with_name("q4.json").read_text())["shards"][name]
    if hashlib.sha256(data).hexdigest()!=info["header"]:
        raise ValueError("unpinned header")
    for k,v in json.loads(data[8:]).items():
        if not k.startswith(PREFIX):
            continue
        out=ROOT/"block0"/k[len(PREFIX):]
        a,b=v["data_offsets"]
        if out.exists() and out.stat().st_size==b-a:
            continue
        with out.with_suffix(out.suffix+".part").open("wb") as f:
            if (ROOT/name).is_file():
                with (ROOT/name).open("rb") as src:
                    src.seek(len(data)+a)
                    while b>a:
                        part=src.read(min(16777216,b-a))
                        if not part: raise ValueError("short read")
                        f.write(part)
                        a+=len(part)
            else:
                while b>a:
                    part=retrieve(name,len(data)+a,min(b-a,33554432))
                    f.write(part)
                    a+=len(part)
        Path(f.name).replace(out)
        print(k,out.stat().st_size,flush=True)


if __name__=="__main__":
    for d in ("headers","block0"):
        (ROOT/d).mkdir(parents=True,exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch,[f"model-{i:05}-of-00033.safetensors" for i in range(1,34)]))
