"""Assemble a self-contained runtime from pinned, separately audited releases."""
from pathlib import Path
import json
import os
import shutil
import sys

from comparison import check

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "graph"))
from reason import digest, verify

CONTEXT = "4e3bb4b58e27a013befee387166312a41a7494b9165fef83db6b5237e385e448"


def export(image, package, destination):
    verify(image)
    report = json.loads((image / "acceptance.json").read_text())
    for name, sha in report["source"].items():
        check(digest(Path("models/qwen3") / name) == sha, "checkpoint changed: " + name)
    check(digest(package / "files.json") == CONTEXT, "Phase 5 release")
    old = json.loads((package / "files.json").read_text())
    check(old["gpu/data.bin"] == report["files"]["data.bin"], "incompatible weights")
    destination.mkdir()
    files, copies = {}, {}

    def add(path, name, expected=None):
        sha = digest(path)
        check(expected is None or sha == expected, "artifact " + name)
        dest = destination / name
        dest.parent.mkdir(exist_ok=True, parents=True)
        if sha in copies:
            os.link(copies[sha], dest)
        else:
            shutil.copy2(path, dest)
            copies[sha] = dest
        files[name] = sha

    add(package / "files.json", "files.json", CONTEXT)
    for name, sha in old.items():
        add(package / name, name, sha)
    for name, sha in report["files"].items():
        if name in ("window", "data.bin", "manifest.json") or name.endswith((".archive", ".metallib")):
            add(image / name, "text/" + name, sha)
    for name in ("comparison.py", "generation.py", "synthesis.py", "engine.py", "requests.jsonl"):
        add(HERE / name, name)
    index = dict(source=report["source"], files=files)
    (destination / "index.json").write_text(json.dumps(index, sort_keys=True, indent=2) + "\n")
    print("runtime", destination, "index", digest(destination / "index.json"), "artifacts", len(files),
          "unique bytes", sum(p.stat().st_size for p in copies.values()))
    print("PASS original checkpoint and both weight images", old["gpu/data.bin"])


if __name__ == "__main__":
    export(*map(Path, sys.argv[1:]))
