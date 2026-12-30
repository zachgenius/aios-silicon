"""Check and summarize the E11 rows in a completed trace. Stdlib only."""
import csv
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def review(trace):
    lines = trace.splitlines()
    if "Suite exit=0" not in lines or "E11 PASS all samples checked against the CPU" not in lines:
        raise ValueError("incomplete trace")
    rows = csv.DictReader(line for line in lines if line.startswith("sample,"))
    by_policy = defaultdict(dict)
    slots = set()
    for row in rows:
        p, k, first, trial, slot = (int(row[x]) for x in ("prompt","interval","first_only","round","slot"))
        group = by_policy[p, k, first]
        if (p, trial, slot) in slots or trial in group:
            raise ValueError("repeated trial")
        slots.add((p, trial, slot))
        data = {key: float(row[key]) for key in ("first_ms","total_ms","gpu_ms","max_gap_ms","max_rel_L2")}
        if not all(map(math.isfinite, data.values())) or not (0<data["first_ms"]<=data["total_ms"]):
            raise ValueError("bad timestamps")
        if (data["gpu_ms"]<=0 or data["max_gap_ms"]<0 or not 0<=data["max_rel_L2"]<1e-4
                or int(row["ids"])!=64 or int(row["submits"])!=first+math.ceil((64-first)/k)):
            raise ValueError("bad sample")
        group[trial] = dict(data, slot=slot)
    expected = {(p,k,f) for p in (1,16) for k in (1,2,4,8,16,32,64) for f in range(1+(k>=4))}
    if set(by_policy)!=expected:
        raise ValueError("different workload matrix")
    print("prompt schedule   first   total     gpu  maxGap  faster_than_k1  paired_ratio")
    for (p,k,f), group in sorted(by_policy.items()):
        if set(group)!=set(range(12)) or {r["slot"] for r in group.values()}!=set(range(12)):
            raise ValueError("incomplete schedule")
        med = [statistics.median(r[key] for r in group.values())
               for key in ("first_ms","total_ms","gpu_ms","max_gap_ms")]
        ratios = [by_policy[p,1,0][t]["total_ms"]/r["total_ms"] for t,r in group.items()]
        label = ("1+" if f else "")+str(k)
        print(f"{p:>6} {label:>8}", *(f"{x:7.2f}" for x in med),
              f"{sum(q>1 for q in ratios):>12}/12 {statistics.median(ratios):>11.2f}x")
    print("Times are in ms. Median of 12 trials per policy. maxGap excludes the first block.")
    return by_policy


if __name__=="__main__":
    review(Path(sys.argv[1]).read_text())
