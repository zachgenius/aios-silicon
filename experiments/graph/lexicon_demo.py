"""Build an untracked, runnable example and smoke-test it outside the source tree."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

from matching import cases, require

root, dest = (Path(x).resolve() for x in sys.argv[1:])
here = Path(__file__).resolve().parent
labels = sorted(w for _, q, _ in cases("fresh") for w in q.words)
(dest / "labels.json").write_text(json.dumps(labels) + "\n")
for file in ("lexicon.py", "matching.py"):
    shutil.copyfile(here / file, dest / file)
subprocess.run([sys.executable, "-B", here / "build_lexicon.py", root, dest / "answers.zip",
                dest / "labels.json"], check=True)
request = dict(words=["mouse", "rabbit", "horse", "elephant"],
               clues=["It carries riders in a saddle.", "This large animal has a trunk.",
                      "This small rodent squeaks.", "It hops with long ears."])
data = json.dumps(request) + "\n"
(dest / "example.jsonl").write_text(data)
p = subprocess.run([sys.executable, "-B", "lexicon.py", "answers.zip"], cwd=dest,
                   input=data, text=True, capture_output=True, check=True, timeout=15)
print(data.strip(), p.stdout.strip())
require(json.loads(p.stdout)["answer"] == ["horse", "elephant", "mouse", "rabbit"], "demo")
print("PASS standalone example", dest)
