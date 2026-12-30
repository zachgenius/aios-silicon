"""Publish a self-tested, relocatable local package without any build files."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from ir import check
from test_window import SOURCE,prompt


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def release(src,dest):
    here=Path(__file__).resolve().parent
    check(not dest.exists() and not dest.is_symlink(),"destination exists")
    report=json.loads((src/"acceptance.json").read_text())
    check(report["contract"]=="window-relative" and report["single"]["recall"]==4,"unverified")
    with TemporaryDirectory(dir=dest.parent) as tmp:
        root=Path(tmp)/"runtime"
        root.mkdir()
        for file,sha in report["files"].items():
            check(Path(file).name==file and (file in ("window","data.bin","manifest.json") or
                  Path(file).suffix in (".archive",".metallib")),"unexpected file")
            shutil.copy2(src/file,root/file)
            check(digest(root/file)==sha,"release copy drift")
        deps=subprocess.check_output(["otool","-L",root/"window"],text=True)
        libs=[Path(s.strip().split(" (")[0]).name for s in deps.splitlines()[1:]]
        check(libs and set(libs)<={"Metal","Foundation","libobjc.A.dylib","libc++.1.dylib",
              "libSystem.B.dylib","CoreFoundation"},"unexpected dependency")
        print("direct dependencies",libs)
        shutil.copy2(here/"phase3_client.py",root/"request.py")
        shutil.copy2(here/"generate.py",root/"generate.py")
        (root/"README.md").write_text(
            "# Local Metal runtime\n\n"
            "Keep all files together. This package contains model weights. "
            "Run `python3 -ISB request.py --self-test` from this directory to check the installation. "
            "See `python3 -ISB request.py --help` for token ID requests.\n")
        shutil.copy2(SOURCE/"tokenizer.json",root/"tokenizer.json")
        check(digest(root/"tokenizer.json")==report["source"]["tokenizer.json"],"tokenizer drift")
        (root/"fixture.json").write_text(json.dumps(prompt(4096))+"\n")
        for name in ("README.md","request.py","fixture.json","generate.py","tokenizer.json"):
            report["files"][name]=digest(root/name)
        (root/"acceptance.json").write_text(json.dumps(report,indent=2)+"\n")
        subprocess.run(["python3","-I","-S","-B",root.resolve()/"request.py","--self-test"],cwd="/",
                       check=True,timeout=600)
        for mode in ("single","window"):
            p=subprocess.run([sys.executable,"-I","-B",root.resolve()/"generate.py",root.resolve(),
                              root.resolve()/"tokenizer.json","The capital of Japan is","--tokens","12",
                              "--eos","13","--mode",mode],cwd="/",capture_output=True,check=True,timeout=60)
            print(mode,p.stderr.decode().strip(),repr(p.stdout.decode()))
            check(p.stdout.strip()==b"Tokyo","text mismatch")
        print("files",len(report["files"])+1,"bytes",sum(f.stat().st_size for f in root.iterdir()),
              "acceptance",digest(root/"acceptance.json"))
        root.rename(dest)
    print("PASS standalone release",dest)


if __name__=="__main__":
    release(Path(sys.argv[1]),Path(sys.argv[2]))
