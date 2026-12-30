"""E368. Offline, comparison-only BF16 export from the pinned original checkpoint."""
from hashlib import file_digest
from pathlib import Path
import os
import subprocess
import sys
import tarfile

BASE = Path("build/e368")
SOURCE = Path("models/qwen35")
REV = "7b923e60af99239b876f33c192b736623ab573cf"
SHA = "f9de435f3b356d0be32198a3db551c100dcf2f6a4c85afb9c0f69a986a422fc0"
MODEL = BASE/"text.gguf"


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def main():
    archive = BASE/"llama.tar.gz"
    if digest(archive)!=SHA:
        raise ValueError("llama.cpp revision")
    print("converter",REV,"source archive",SHA)
    with tarfile.open(archive) as tar:
        for entry in tar:
            parts = Path(entry.name).parts
            if not entry.isfile() or len(parts)<2 or parts[1] not in ("conversion","gguf-py","convert_hf_to_gguf.py"):
                continue
            if parts[0]!="llama.cpp-"+REV or ".." in parts:
                raise ValueError("archive layout")
            if entry.name.endswith(".py") and tar.extractfile(entry).read()!=(BASE/Path(*parts[1:])).read_bytes():
                raise ValueError("converter source drift")
    for name,h in [
        ("config.json","b90b86f35c8e6925ef74ee04d0e758f0a845c83a42089ad82bbaa948de9b4204"),
        ("tokenizer.json","fe000e3ed39ed12b8d2481d527d44f93c65d37e87645d2dcc80d1bf9d50d2927"),
        ("model.safetensors-00001-of-00001.safetensors","c2b1e5a17d9c1e27685d92ed9b382911ebb99955ecd89052d1721241adfbab6c")]:
        if digest(SOURCE/name)!=h:
            raise ValueError("changed source "+name)
        print(name,h)
    env = dict(os.environ,HF_HUB_OFFLINE="1",OMP_NUM_THREADS="4")
    env.pop("NO_LOCAL_GGUF",None)
    cmd = [sys.executable,"-B",BASE/"convert_hf_to_gguf.py",SOURCE,"--no-mtp","--outtype","bf16","--outfile",MODEL]
    print("command",*cmd,flush=True)
    p = subprocess.run(cmd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=300)
    (BASE/"convert.log").write_text(p.stdout)
    if p.returncode:
        print(p.stdout[-1400:])
        raise ValueError("comparison export")
    print("PASS text export",MODEL.stat().st_size,digest(MODEL))


if __name__=="__main__":
    main()
