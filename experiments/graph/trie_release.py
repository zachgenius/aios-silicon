"""Export the chosen scorer separately. Leave the E499 release untouched."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from matching import require
from reason import digest, verify
from trie_build import build
from trie_test import check_program


def export(root, compiler, package, output):
    verify(root)
    ref = package/"gpu/panel"
    require(digest(ref) == "ddf84d994fc5e9a9c39c435f6c58f149799afe497eb458a3f24554b7a5d7fccc", "control")
    with TemporaryDirectory(dir=output.parent) as tmp:
        src = Path(tmp).resolve()
        exe = build(root,compiler,src,(1,1),True,True,True)
        check_program(ref,[exe,"compact"])
        output.mkdir()
        for p in src.iterdir():
            if p.name=="data.bin":
                os.link(p,output/p.name)
            elif p.suffix in (".archive",".metallib") or p==exe:
                shutil.copy2(p,output/p.name)
    libs = subprocess.check_output(["otool","-L",output/"branches"],text=True)
    print(libs)
    require("Metal.framework" in libs and not any(s in libs.lower() for s in
            ("torch","mlx.","llama","ggml","coreml","accelerate")), "dependency")
    files = {p.name:digest(p) for p in output.iterdir()}
    record = dict(original=digest(root/"data.bin"),files=files)
    index = output/"index.json"
    index.write_text(json.dumps(record,indent=2,sort_keys=True)+"\n")
    print("published",output,"index",digest(index),"files",len(files),
          "bytes",sum(p.stat().st_size for p in output.iterdir()))
    check_program(ref,[output/"branches","compact"])


if __name__ == "__main__":
    export(*(Path(s).resolve() for s in sys.argv[1:]))
