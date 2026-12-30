"""Audit the paired E16 source and archive runs, counting unique prompts once."""
import csv
import itertools
import math
from pathlib import Path
import sys

NAMES = ("Lily", "Tim", "Timmy")
HISTORIES = ("hold", "give", "swap", "both")
METHODS = ("greedy", "logp", "chosen", "symbolic")


def review(text):
    lines = text.splitlines()
    cmd = "$ build/pack/image/decode --image build/pack/image --verification-tests"
    archive = lines.index(cmd)
    entries = [line for line in lines if line.startswith("verify,")]
    if (lines[-1:] != ["Suite exit=0"] or "Clean working tree" not in lines
            or sum(line.startswith("E16 PASS") for line in lines) != 2
            or not any("strict archive hit for fork_two" in line for line in lines[archive:archive+2])
            or sum(line.startswith("verify,") for line in lines[:archive]) != 97
            or len(entries) != 194 or entries[:97] != entries[97:]):
        raise ValueError("expected a clean, complete, matching source and archive run")
    pairs = tuple(itertools.combinations(NAMES, 2))
    expected = set(itertools.product("01", pairs, (0, 1), HISTORIES, (0, 1)))
    rows = {}
    for row in csv.DictReader(entries[:97]):
        pair = row["a"], row["b"]
        start, rev = int(row["start"]), int(row.pop("reverse"))
        key = row["template"], pair, start, row["history"]
        expected.remove((*key, rev))
        if key in rows and rows[key] != row:
            raise ValueError(f"candidate order changed {key}")
        gold = start ^ int(row["history"] in ("give", "swap"))
        scores = float(row["score_a"]), float(row["score_b"])
        if (not all(map(math.isfinite, scores)) or max(scores) > 0
                or int(row["logp"]) != (scores[1] > scores[0] or
                                       (rev and scores[0] == scores[1]))
                or row["greedy"] not in ("0", "1")
                or any(int(row[k]) != gold for k in ("gold", "chosen", "symbolic"))):
            raise ValueError(f"bad score, label or verification for {key}")
        prefix, decision, total = (int(row[k]) for k in ("prefix", "decision", "total"))
        if not (prefix > 0 and prefix+14 == decision == total-8 <= 120
                and 0 <= float(row["rel_L2"]) < 1e-4):
            raise ValueError(f"unexpected work, early stop or replay error for {key}")
        rows[key] = row
    if expected:
        raise ValueError("missing paired cases")

    def report(label, subset):
        hits = [sum(r[k] == r["gold"] for r in subset) for k in METHODS]
        print(label, len(subset), *hits)

    data = list(rows.values())
    print("group prompts", *METHODS)
    report("all", data)
    for field, values in (("template", ("0", "1")), ("history", HISTORIES)):
        for v in values:
            report(f"{field}-{v}", [r for r in data if r[field] == v])
    print("name eligible gold", *METHODS)
    for name in NAMES:
        subset = [r for r in data if name in (r["a"], r["b"])]
        print(name, len(subset), *(sum((r["a"], r["b"])[int(r[k])] == name for r in subset)
                                   for k in ("gold", *METHODS)))
    print("greedy and logp disagree", sum(r["greedy"] != r["logp"] for r in data))
    for key in ("prefix", "decision", "total"):
        print(key, sum(int(r[key]) for r in data))
    print("worst relative L2", max(float(r["rel_L2"]) for r in data))


if __name__ == "__main__":
    review(Path(sys.argv[1]).read_text())
