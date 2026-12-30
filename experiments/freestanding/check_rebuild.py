"""Recompile from each checkpoint without the old generated graph and verify artifact identity."""
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from build import HERE,check,digest
from run_typed import Image


def verify(source,root,export=None):
    saved=Image(root)
    check(not any(x in sys.modules for x in ("numpy","torch","transformers","mlx")),"client imports")
    print("package",source,saved.digest)
    with TemporaryDirectory(dir="build/capture") as tmp:
        out=Path(tmp)/"guest"
        subprocess.run([sys.executable,"-B","-u",HERE/"compile_guest.py",source,out],check=True)
        meta=json.loads((out/"guest.json").read_text())
        files=("program.inc","guest.bin","launch","data.bin","tokenizer.json","guest.json")
        for name in files:
            check(digest(root/name)==digest(out/name),"changed "+name)
        check(meta["program"]==digest(out/"program.inc"),"program")
        check(not (out/"graph.inc").exists(),"unexpected legacy input")
        if export is not None:
            export.mkdir()
            for name in files:
                # Clone the existing verified weights on APFS to save disk space.
                src=root if name=="data.bin" else out
                subprocess.run(["cp","-c",src/name,export/name],check=True)
            check(Image(export).digest==saved.digest,"export drift")
            print("verified export",export,saved.digest)
        # Deliberately damage the disposable index and verify refusal before launch.
        meta["files"]["guest.bin"]="0"*64
        (out/"guest.json").write_text(json.dumps(meta))
        try:
            Image(out)
        except ValueError as exc:
            check(str(exc)=="changed guest.bin","wrong rejection")
        else:
            raise AssertionError("accepted invalid digest")
    print("PASS reproducible build, runtime imports, invalid digest rejection",source)


if __name__=="__main__":
    check(len(sys.argv) in (2,4),"image root [prior root export root]")
    selected=Path(sys.argv[1])
    prior=Path(sys.argv[2]) if len(sys.argv)==4 else selected
    for name,base in (("models/graphs/pythia70m",selected),("models/graphs/smollm2",prior),
                      ("models/qwen3",prior)):
        source=Path(name)
        dest=Path(sys.argv[3])/source.name if len(sys.argv)==4 else None
        verify(source,base/source.name,dest)
