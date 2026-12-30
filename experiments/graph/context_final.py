"""Post-review comparison for identical prepared modes. Export a CPU-only kit."""
from collections import Counter
import json
from pathlib import Path
import shutil
from statistics import median, mean
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from assignment_router import reason
from context_cases import pairs, fixtures
from context_router import Context
from matching import Problem, require
from panel import packed
from panel_bench import external, CONTROL
from reason import digest, verify, worker
from reverse_table import compile_lexicon


def compare(t, root, package, other):
    labels = {w for _, q, _ in fixtures("test") for w in q.words}
    forms = [json.loads(line) for line in (package/"forms.jsonl").read_text().splitlines()]
    commands = {"native":[package/"gpu/panel"], "shared":[other, "shared", CONTROL]}
    for rep in range(2):
        tables, caches = {}, {}
        for name in list(commands)[::(-1 if rep else 1)]:
            print("compile", rep, name)
            cmd = [other, "profile", CONTROL] if name == "shared" else None
            tables[name] = compile_lexicon(t, root, labels, cmd)
            start = perf_counter()
            with worker(commands[name]) as p:
                op = Context(t, lambda x,y: packed(p,x,y))
                for row in forms:
                    op(Problem(tuple(row["words"]), tuple(row["clues"])))
            print("role_setup_ms", name, round((perf_counter()-start)*1000, 3),
                  "probes", op.probes, "uncertain", op.uncertain)
            op.score = None
            caches[name] = op
        print("identical role decisions", caches["native"].entries == caches["shared"].entries)
        results = {name:[] for name in commands}
        for index,(key,q,target) in enumerate(pairs("test",rep)):
            for name in list(commands)[::(-1 if (rep+index)%2 else 1)]:
                start = perf_counter()
                ans = reason(t, tables[name], q, context=caches[name])
                ms = (perf_counter()-start)*1000
                results[name].append((ms,ans.answer,target,ans.status))
                print(rep, key, name, ans.route, ans.answer, target, round(ms, 5))
        for name, rows in results.items():
            times = [x[0] for x in rows]
            require(len(rows)==128, "coverage")
            print("summary", rep, name, "exact", sum(x==y for _,x,y,_ in rows), "by20",
                  sum(x==y and ms<=20 for ms,x,y,_ in rows), "median/mean/max",
                  *(round(fn(times),5) for fn in (median,mean,max)), dict(Counter(x[-1] for x in rows)))
        print("same paths", sum(x[1] == y[1] for x,y in zip(*results.values())))


def kit(pkg, dest):
    require(not any(dest.iterdir()), "expected new directory")
    for f in pkg.iterdir():
        if f.is_file() and (f.suffix == ".py" or f.name in
                ("answers.zip", "files.json", "roles.json", "contrast.jsonl", "labels.json")):
            shutil.copyfile(f, dest / f.name)
    require(not (dest/"gpu").exists(), "offline artifact")
    wire = (dest/"contrast.jsonl").read_text()
    p = subprocess.run([sys.executable, "-B", "order_service.py", "--policy", "prepared",
                        "--profiles", "roles.json"], input=wire, cwd=dest, capture_output=True,
                       text=True, check=True, timeout=15)
    rows = list(map(json.loads, p.stdout.splitlines()))
    require(len(rows)==2 and all(x["starts"]==0 and x["route"]=="reuse" for x in rows)
            and rows[0]["answer"] != rows[1]["answer"], "standalone replay")
    print(p.stdout.strip())
    print("PASS standalone", dest, "bytes", sum(x.stat().st_size for x in dest.iterdir()),
          "table", digest(dest/"answers.zip"))


if __name__ == "__main__":
    root, pkg, dest = (Path(x).resolve() for x in sys.argv[1:])
    t = verify(root)
    with TemporaryDirectory(dir="build/capture") as tmp:
        compare(t, root, pkg, external(Path(tmp).resolve()))
    kit(pkg, dest)
