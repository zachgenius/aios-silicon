"""Review E22 request work, parity and paired end-to-end timings from clean traces."""
import csv
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median
import sys

from qwen import check, FIXTURES, review as check_direct

# Each task supplies prompt IDs, reserved output IDs and actual output IDs.
TASKS = {"short": (5, 12, 12), "long": (5, 64, 64),
         "early": (25, 32, 13), "pens": (40, 64, 52)}
POLICIES = ("direct", "replay", "auto")
ORDERS = ("012", "210", "120", "021", "201", "102")


def records(lines, kind):
    data = {}
    for line in lines:
        if line.startswith(f"E22 {kind}="):
            fields = dict(field.split("=") for field in line.split()[1:])
            key = fields[kind]
            check(key not in data, "duplicate check")
            data[key] = fields
    return data


def verify_outputs(lines):
    parity, numeric = records(lines, "parity"), records(lines, "numeric")
    check(set(parity) == set(TASKS) and set(numeric) == set(TASKS) | {"raw", "chat"},
          "incomplete oracle records")
    outputs = {}
    for task, (prompt, cap, count) in TASKS.items():
        row = parity[task]
        ids = list(map(int, row["ids"].rstrip(",").split(",")))
        end = {151643, 151645}
        check(len(ids) == count and all(0 <= v < 151669 for v in ids)
              and not end.intersection(ids[:-1]) and (ids[-1] in end) == (count < cap)
              and row["stop"] == ("eos" if count < cap else "length"), "output or stop drift")
        outputs[task] = ids
        n = prompt + count - 1
        check(tuple(int(row[k]) for k in ("prompt", "generated", "positions", "layers", "logits"))
              == (prompt, count, n, 28*n, 151936*n), "wrong reference workload")
        check(all(0 <= float(row[k]) < 1e-3 for k in ("max_layer", "max_logits")), "CPU replay drift")
        sample = numeric[task]
        check(int(sample["selected"]) == count and int(sample["logits"]) == count*151936
              and 0 <= float(sample["cpu_rel"]) < 1e-3 and float(sample["direct_rel"]) == 0,
              "indirect logits differ")
    check(outputs["short"] == outputs["long"][:12] == FIXTURES["raw"][2]
          and outputs["early"] == FIXTURES["chat"][2], "E20 output mismatch")
    pens = [list(map(int, row["ids"].split())) for row in
            csv.DictReader(s for s in lines if s.startswith("qcap,"))
            if row["case"] == "1" and row["limit"] == "64"]
    check(pens == [outputs["pens"]]*3, "E21 output mismatch")
    return outputs


def parse(text):
    check_direct(text)
    lines = text.splitlines()
    allowed = ("E22 indirect_archive_hits=9 trunk=254 whole=259 ",
               "E22 indirect_archive_hits=10 trunk=254 whole=259 gate=fixed ")
    check(sum(s.startswith(allowed) for s in lines)==1, "unexpected benchmark program")
    for marker in ("E22 PASS both immediate EOS",
                   "E22 PASS 72 matched native trials"):
        check(sum(s.startswith(marker) for s in lines) == 1, "missing controls or incomplete timing")
    outputs = verify_outputs(lines)
    rows = list(csv.DictReader(x for x in lines if x.startswith("qpair,")))
    check(len(rows) == 72, "expected 72 samples")
    samples = {}
    for row, (r, index, slot) in zip(rows, product(range(6), range(4), range(3))):
        j = (index+r) % 4
        task = list(TASKS)[j]
        policy = POLICIES[int(ORDERS[(r+j) % 6][slot])]
        check((int(row["round"]), int(row["index"]), int(row["slot"]), row["task"], row["policy"])
              == (r, index, slot, task, policy), "unbalanced schedule")
        prompt, cap, count = TASKS[task]
        commits = {"direct": (prompt+7)//8 + count-1, "replay": count, "auto": 1}[policy]
        check(tuple(int(row[k]) for k in ("prompt", "cap", "count", "steps", "commits", "waits"))
              == (prompt, cap, count, prompt+count-1, commits, commits)
              and row["stop"] == ("eos" if count < cap else "length"), "work drift")
        visible, total, gpu = (float(row[k]) for k in ("visible_ms", "total_ms", "gpu_ms"))
        check(isfinite(total) and 0 < visible <= total and 0 < gpu <= total and
              (visible == total) == (policy == "auto"), "invalid latency")
        samples[task, policy, r] = (visible, total, gpu, count*1000/total)
    return outputs, samples


def summary(samples):
    print("task mode medians: first-visible ms, total ms, GPU ms, generated IDs/s including prefill")
    for task, policy in product(TASKS, POLICIES):
        values = [samples[task, policy, r] for r in range(6)]
        print(task, policy, *(round(median(series), 3) for series in zip(*values)))
    for policy in ("direct", "replay"):
        ratios = []
        for task in TASKS:
            paired = [samples[task, policy, r][1]/samples[task, "auto", r][1] for r in range(6)]
            ratios.extend(paired)
            print(task, policy+"/auto", "median", round(median(paired), 4),
                  "wins", sum(x > 1 for x in paired), "/6")
        print(policy+"/auto overall", round(median(ratios), 4), sum(x > 1 for x in ratios), "/24")


if __name__ == "__main__":
    check(len(sys.argv) > 1, "provide a QWEN=only trace")
    expected = None
    runs = []
    for path in sys.argv[1:]:
        print(path)
        outputs, samples = parse(Path(path).read_text())
        check(expected is None or expected == outputs, "repeat output drift")
        expected = outputs
        summary(samples)
        runs.append(samples)
    if len(runs)>1:
        changes = [100*(1-s[task, "auto", r][1]/s[task, "direct", r][1])
                   for s in runs for task in TASKS for r in range(6)]
        print("pooled paired wall reduction percent", round(median(changes), 3),
              "wins", sum(x>0 for x in changes), "/", len(changes))
        for task, policy in product(TASKS, POLICIES):
            observations = [s[task, policy, r] for s in runs for r in range(6)]
            print(task, policy, *(round(median(column), 2) for column in zip(*observations)))
