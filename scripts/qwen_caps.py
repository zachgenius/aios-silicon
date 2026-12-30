"""Review capped greedy generations. A final integer match alone is not a full answer."""
import csv
from itertools import product
from math import isfinite
from pathlib import Path
import re
from statistics import median
import sys
from qwen import check, review

CAPS = (8, 32, 64)


def cap_review(text):
    review(text)
    lines = text.splitlines()
    check(any(line.startswith("E21 PASS 18") for line in lines), "missing cap controls")
    records = list(csv.DictReader(s for s in lines if s.startswith("qcap,")))
    check(len(records) == 18, "incomplete cap runs")
    outputs, times = {}, {}
    order = product(range(2), range(3), range(3))
    for row, (i, trial, slot) in zip(records, order):
        cap = CAPS[(trial+slot) % 3]
        check(tuple(int(row[k]) for k in ("case", "round", "slot", "limit")) ==
              (i, trial, slot, cap), "invalid schedule")
        key = i, cap
        first, total = float(row["first_ms"]), float(row["total_ms"])
        check(isfinite(total) and 0 < first <= total, "invalid elapsed time")
        times.setdefault(key, []).append((first, total))
        ids = tuple(map(int, row["ids"].split()))
        prompt = int(row["prompt"])
        check(0 < len(ids) == int(row["generated"]) <= cap and 0 < prompt <= 128-cap
              and all(0 <= v < 151669 for v in ids), "out of bounds")
        end = {151643, 151645}
        check(not end.intersection(ids[:-1]) and
              ((row["stop"] == "eos" and ids[-1] in end) or
               (row["stop"] == "length" and len(ids) == cap and ids[-1] not in end)), "bad stop")
        item = ids, bytes.fromhex(row["hex"]), row["stop"], prompt
        check(outputs.setdefault(key, item) == item, "nondeterministic response")
    for i, expected in enumerate(("4", "17")):
        full, raw, _, prompt = outputs[i, 64]
        for cap in CAPS:
            ids, data, stop, length = outputs[i, cap]
            check(length == prompt and ids == full[:cap] and raw.startswith(data), "prefix mismatch")
            answer = data.decode("utf-8", errors="replace")
            nums = re.findall(r"-?\d+", answer)
            first, total = map(median, zip(*times[i, cap]))
            print(f"case={i} cap={cap} ids={len(ids)} stop={stop} first={first:.2f} total={total:.2f}"
                  f" strict={answer.strip()==expected} final_integer={nums[-1:]==[expected]} {answer!r}")


if __name__ == "__main__":
    cap_review(Path(sys.argv[1]).read_text())
