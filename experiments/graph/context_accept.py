"""Compare live and exported contextual decisions. Offline runs get no GPU artifacts."""
from collections import Counter
import json
from pathlib import Path
import shutil
from statistics import mean, median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from context_cases import pairs
from matching import require


def invoke(directory, tool, args, wire, *, valid=True):
    tick = perf_counter()
    cmd = [sys.executable, "-I", "-B", "-c",
           "import runpy,sys;sys.path.insert(0,sys.argv.pop(1));"
           "runpy.run_module(sys.argv.pop(1),run_name='__main__')", directory, tool, *args]
    p = subprocess.run(cmd, input=wire, text=True, capture_output=True, cwd="/", timeout=120)
    print(tool, args, "rc", p.returncode, "wall_ms", round((perf_counter()-tick)*1000, 2))
    require((p.returncode == 0) == valid, p.stderr[-600:])
    if tool == "context_prepare":
        print(p.stdout.strip())
    return p


def check(pkg, tmp):
    for p in pkg.iterdir():
        if p.is_file() and (p.suffix == ".py" or p.name in ("answers.zip", "files.json")):
            shutil.copyfile(p, tmp/p.name)
    require(not (tmp/"gpu").exists(), "offline directory")
    print("cpu_files_bytes", sum(f.stat().st_size for f in tmp.iterdir()))
    raw = list(pairs("test")) + list(pairs("test", 1))
    queries = [json.dumps(dict(words=q.words, clues=q.clues)) + "\n" for _,q,_ in raw]
    # No solutions. Replace actual descriptions with unrelated spans for preparation.
    from context_cases import TEST
    fields = ["cold mornings", "blue skies", "hot afternoons", "long nights"]
    prep = "".join(json.dumps(dict(words=raw[0][1].words, clues=[
        form.format(a,b) for a,b in zip(fields, fields[1:]+fields[:1])]))+"\n" for form, _ in TEST)
    profiles = tmp / "roles.json"
    invoke(pkg, "context_prepare", [profiles], prep)
    saved = json.loads(profiles.read_text())
    require(len(saved["entries"]) == 4, "expected four frames")
    print("role_bytes", profiles.stat().st_size)
    wire = "".join(queries)
    results = {}
    for mode, directory, args in [("context", pkg, []), ("prepared", tmp, ["--profiles", profiles])]:
        reply = invoke(directory, "order_service", ["--policy", mode, *args], wire)
        records = list(map(json.loads, reply.stdout.splitlines()))
        require(len(records) == len(raw), "framing")
        routes = Counter(x["route"] for x in records)
        print(mode, dict(routes), "starts", records[-1]["starts"])
        require(records[-1]["starts"] == int(mode=="context"), "worker")
        require(routes["probe"] == (4 if mode=="context" else 0) and routes["reuse"]+routes["probe"] == 256,
                "unexpected fallback")
        results[mode] = [x["answer"] for x in records]
        for start in (0, 128):
            rows = records[start:start+128]
            hits = [tuple(x["answer"]) == target for x,(_,_,target) in zip(rows,raw[start:start+128])]
            times = [x["ms"] for x in rows]
            print(mode, "order", start//128, "correct", sum(hits), "by20",
                  sum(a and b <= 20 for a,b in zip(hits,times)), "median/mean/max",
                  *(round(fn(times), 5) for fn in (median, mean, max)))
    require(results["context"] == results["prepared"], "offline parity")
    sample = json.loads(queries[0])
    missing = dict(sample, clues=["Notice the second phrase."]*4)
    bad = dict(sample, steps=[["swap",0,4]])
    first = results["prepared"][0]
    changes = dict(sample, steps=[["swap",0,1],["before", first[1],first[0]]])
    jobs = [sample, missing, bad, changes, sample]
    reply = invoke(tmp, "order_service", ["--policy","prepared","--profiles",profiles],
                   "".join(json.dumps(q)+"\n" for q in jobs))
    records = list(map(json.loads, reply.stdout.splitlines()))
    require([x["status"] for x in records] == ["ok","needs_model","unsupported","ok","ok"], "status")
    require(records[0]["answer"] == records[-1]["answer"] == first and
            records[3]["answer"] == [first[1],first[0],*first[2:]], "temporal replay")
    for field in ("entries", "binding"):
        changed = dict(saved)
        changed[field] = {"00"*32: 5} if field == "entries" else {}
        corrupt = tmp/"invalid.json"
        corrupt.write_text(json.dumps(changed))
        p = invoke(tmp, "order_service", ["--policy","prepared","--profiles",corrupt], queries[0], valid=False)
        require(not p.stdout and "profile" in p.stderr, "corrupt entries")
    # Publish only after the offline and mixed-path checks pass.
    for name, text in [("roles.json", profiles.read_text()), ("forms.jsonl", prep),
                       ("contrast.jsonl", queries[0]+queries[1])]:
        dest = pkg/name
        if dest.exists():
            require(dest.read_text() == text, "different existing file")
        else:
            with dest.open("x") as output:
                output.write(text)
    print("PASS live/prepared parity for 256 requests, unknown, invalid, replay and binding")


if __name__ == "__main__":
    with TemporaryDirectory(dir="build/capture") as tmp:
        check(Path(sys.argv[1]).resolve(), Path(tmp).resolve())
