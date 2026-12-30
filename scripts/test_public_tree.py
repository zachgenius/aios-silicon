"""Check the staged public tree without requiring any research records."""
from pathlib import PurePosixPath
import posixpath
import re
import subprocess

from release import ROOT, PUBLIC_DOCS, REQUIRED, check, git, require


def validate():
    for example in ("results/old.txt", "docs/STATUS.md", "docs/data.json", "EXPERIMENTS.md",
                    "experiments/demo/notes.md", "research/measurements.tsv", "traces/output.json",
                    "timings.json", "experiments/demo/run.txt"):
        try:
            check(example, b"sample")
        except ValueError:
            continue
        raise ValueError("unexpected public path "+example)

    index = {}
    for line in git("ls-files", "-s", "-z").decode().split("\0"):
        if not line:
            continue
        metadata, name = line.split("\t", 1)
        mode, oid, stage = metadata.split()
        require(mode in ("100644", "100755") and stage=="0", f"invalid index entry {name}")
        index[name] = oid
    require(REQUIRED <= index.keys(), "missing public source files")
    # Inspect staged blobs even when a working copy has unstaged changes.
    objects = subprocess.check_output(["git", "cat-file", "--batch"], cwd=ROOT,
                                      input="".join(oid+"\n" for oid in index.values()).encode())
    offset = 0
    docs = {}
    for name, oid in index.items():
        end = objects.index(b"\n", offset)
        digest, kind, size = objects[offset:end].decode().split()
        require(digest==oid and kind=="blob", f"unexpected object {name}")
        data = objects[end+1:end+1+int(size)]
        offset = end+2+int(size)
        check(name, data)
        if name in PUBLIC_DOCS:
            docs[name] = data.decode()
    for name, text in docs.items():
        for link in re.findall(r"\]\(([^)]+)\)", text):
            if link.startswith(("https://", "http://", "mailto:")):
                continue
            path, _, anchor = link.partition("#")
            target = posixpath.normpath(str(PurePosixPath(name).parent/path)) if path else name
            require(target in index or any(p.startswith(target+"/") for p in index),
                    f"broken link in {name} to {link}")
            if anchor and target in docs:
                headings = re.findall(r"^#+ (.*)$", docs[target], re.M)
                require(any(re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-")==anchor for h in headings),
                        f"broken heading in {name} to {link}")
    print(f"PASS {len(index)} public files, {len(docs)} approved guides and project documents")


if __name__ == "__main__":
    validate()
