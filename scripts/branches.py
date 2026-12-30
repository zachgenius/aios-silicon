"""Independently review a completed IMAGE=1 trace from E13-E15."""
import csv
import itertools
import math
from pathlib import Path
import sys


def review(text):
    lines = text.splitlines()
    if not (lines[-1:] == ["Suite exit=0"] and
            any(line.startswith("E14 PASS") for line in lines) and
            any("strict archive hit for fork_two" in line for line in lines) and
            sum(line.startswith("E13 PASS") for line in lines) == 2):
        raise ValueError("missing source, saved-plan or archive evidence")
    entries = [line for line in lines if line.startswith("case,")]
    if len(entries) != 34 or entries[:17] != entries[17:]:
        raise ValueError("source/archive records differ or are incomplete")
    remaining = set(itertools.product(("ball","book","hat","toy"), range(2), (1,2)))
    baseline = work = peak = reused = 0
    greedy = fork = changes = first_greedy = first_fork = 0
    for row in csv.DictReader(entries[:17]):
        obj = row["object"]
        start, transfers, gold, g, f, prefix, steps, rows, recycled = (
            int(row[k]) for k in "start transfers gold greedy winner prefix work rows reused".split())
        remaining.remove((obj,start,transfers))
        if gold != (start ^ (transfers % 2)) or g not in (0,1) or f not in (0,1):
            raise ValueError("bad task label or answer")
        left, right = float(row["lily_logp"]),float(row["tim_logp"])
        if not all(map(math.isfinite,(left,right))) or f != int(right>left):
            raise ValueError("inconsistent scores")
        if not 0 <= float(row["rel_L2"]) < 1e-4:
            raise ValueError("logit mismatch")
        # All 16 measured cases reach the horizon and continue for all 8 IDs.
        if not (0 < prefix and steps == prefix+22 <= 128 and rows == prefix+15 and recycled == 7):
            raise ValueError("unexpected EOS or work count")
        baseline += prefix
        work += steps
        peak = max(peak,rows)
        reused += recycled
        greedy += g == gold
        fork += f == gold
        first_greedy += g == 0
        first_fork += f == 0
        if g != f:
            changes += 1
            print(f"{obj} from {start}, transfers={transfers}, gold={gold}, greedy={g}, selected={f}")
    if remaining:
        raise ValueError("missing cases")
    print(f"16 unique cases, repeated from archive. Greedy {greedy}/16, fork {fork}/16, changed {changes}.")
    print(f"Lily selections: greedy {first_greedy}/16, fork {first_fork}/16.")
    print(f"Forward steps: greedy {baseline}, selection {work-16*8}, including tail {work},"
          f" with two independent prefills {work+baseline}.")
    print(f"Peak logical rows {peak}, released slots reused {reused} across 16 requests.")


if __name__ == "__main__":
    review(Path(sys.argv[1]).read_text())
