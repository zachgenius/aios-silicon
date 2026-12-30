"""E56 checked, serial projection experiment. All printed phase values are in us."""
from hashlib import file_digest
import math
import os
from pathlib import Path
import re
from statistics import median
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "q4"))
from load_guard import idle_required

DIGEST = "a0e872474d1b4da0154dec1f4c795f21309d53a4e1f7cedb9da1cd72511c999b"
BACKENDS = {"CPU": ["--cpu"], "Metal": [], "ANE": ["--ane"]}
ORDER = tuple(BACKENDS)
TRIALS = 15


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fixture():
    with open("build/ane/query.bin", "rb") as f:
        require(file_digest(f, "sha256").hexdigest() == DIGEST, "unexpected Qwen3 fixture")
    print("E56 fixture", DIGEST)


def snapshot():
    idle_required()
    raw = subprocess.check_output(["ioreg", "-r", "-c", "AGXAccelerator", "-d", "1"], text=True)
    for field in ("Device", "Renderer"):
        match = re.search(r'"' + field + r' Utilization %"=(\d+)', raw)
        require(match and 0 <= int(match[1]) <= 100, "utilization unavailable")
        print(field, "utilization %", match[1])


def parse(name, lines):
    require(lines.count("E51 weight_scale=1024 exact_weight_recovery=2097152") == 1, "scale")
    require(lines.count(f"E51 {name}_basis count=131072 rel_l2=0 max_abs=0") == 1, "basis")
    ending = "ANE runtime" if name == "ANE" else name
    require(lines[-1].startswith(f"E51 {ending} PASS repeated basis identical"), "missing pass")
    for label, limit in (("FP16_cast", 0.001), (name+"_dense", 0.01 if name=="ANE" else 0.0001)):
        matches = [line.split() for line in lines if line.startswith(f"E51 {label} count=131072 ")]
        require(len(matches) == 1 and len(matches[0]) == 5, "missing numeric check")
        fields = dict(part.split("=") for part in matches[0][3:])
        maximum = float(fields["max_abs"])
        require(0 <= float(fields["rel_l2"]) <= limit and math.isfinite(maximum) and maximum >= 0,
                "numerical gate")
    rows = []
    for line in lines:
        if not line.startswith("phase "):
            continue
        parts = line.split()
        require(len(parts)==7 and parts[1:3] == [name, str(len(rows))], "backend or trial index")
        row = tuple(map(float, parts[3:]))
        up, sync, down, total = row
        require(all(math.isfinite(v) and v >= 0 for v in row) and min(sync, total)>0, "invalid phase")
        require(abs(up+sync+down-total) <= 0.002001, "inconsistent rounded phases")
        require((up==down==0) if name=="CPU" else (up>0 and down>0), "copy boundary")
        rows.append(row)
    require(len(rows) == TRIALS, "incomplete group")
    return rows


def stats(rows):
    return [(median(values), max(values)) for values in
            zip(*[(a,b,c,a+c,d) for a,b,c,d in rows])]


def run():
    require(os.environ.get("WITH_ANE")=="1", "explicit WITH_ANE=1 required")
    fixture()
    results = []
    print("E56 phase columns upload synchronous download total (us)")
    for order in (ORDER, ORDER[::-1]):
        groups = {}
        for name in order:
            snapshot()
            print("E56 start", len(results)+1, name, flush=True)
            proc = subprocess.run(["build/ane/query", *BACKENDS[name], "--scaled"],
                                  env=dict(os.environ, AIOS_PROJECTION_TIMING="1"),
                                  stdout=subprocess.PIPE, text=True, check=True)
            print(proc.stdout, end="", flush=True)
            snapshot()
            groups[name] = parse(name, proc.stdout.splitlines())
        results.append(groups)
    print("E56 us median/max upload, synchronous, download, paired copies, total")
    for index, groups in enumerate(results, 1):
        for name, rows in groups.items():
            print("summary", index, name, *(f"{m:.3f}/{peak:.3f}" for m,peak in stats(rows)))
    print("E56 transfer PASS two orders, 90 checked trials")


if __name__ == "__main__":
    if sys.argv[1:] == ["--fixture"]:
        fixture()
    elif len(sys.argv) == 1:
        run()
    else:
        raise SystemExit("usage: transfer.py [--fixture]")
