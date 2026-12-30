"""Review E17 paired wall and command durations on the native image."""
import csv
import math
from pathlib import Path
from statistics import median
import sys


def review(text):
    lines = text.splitlines()
    if (lines[-1:] != ["Suite exit=0"] or "Clean working tree" not in lines
            or not any(line.startswith("E17 PASS") for line in lines)):
        raise ValueError("missing clean completed timing run")
    command = lines.index("$ build/pack/image/decode --image build/pack/image --prefix-benchmark")
    if "strict archive hit for fork_two" not in lines[command+1]:
        raise ValueError("missing archive evidence for timing")
    entries = [line for line in lines[command:] if line.startswith("prefill,")]
    if len(entries) != 97:
        raise ValueError("incomplete run")
    lengths = (1, 16, 64, 128)
    rows = iter(csv.DictReader(entries))
    pairs = {n: [] for n in lengths}
    for trial in range(1, 13):
        for pos in range(4):
            index = (pos+trial) % 4
            length = lengths[index]
            pair = {}
            for slot in range(2):
                row = next(rows)
                repeat = (trial+index+slot) % 2
                keys = ("round", "slot", "prefix", "repeat")
                if tuple(int(row[k]) for k in keys) != (trial, slot, length, repeat):
                    raise ValueError("unexpected schedule")
                steps = int(row["steps"])
                # All four measured inputs filled both horizons and the tail.
                if int(row["tail"]) != 8 or steps != length * (1+repeat) + 22:
                    raise ValueError("invalid work count")
                for k in ("wall_ms", "gpu_ms"):
                    if not (math.isfinite(float(row[k])) and float(row[k]) > 0):
                        raise ValueError("invalid duration")
                pair[repeat] = row
            if (pair[0]["tail"] != pair[1]["tail"]
                    or int(pair[1]["steps"]) - int(pair[0]["steps"]) != length):
                raise ValueError("unmatched work")
            pairs[length].append(pair)
    for length, samples in pairs.items():
        steps = {tuple(int(p[m]["steps"]) for m in range(2)) for p in samples}
        if len(steps) != 1:
            raise ValueError("step counts varied")
        print("prefix", length, "steps shared/repeated", *steps.pop())
        for k in ("wall_ms", "gpu_ms"):
            a, b = ([float(p[m][k]) for p in samples] for m in range(2))
            wins = sum(x < y for x, y in zip(a, b))
            ratios = [y/x for x, y in zip(a, b)]
            print(f"  {k} {median(a):.3f} [{min(a):.3f}, {max(a):.3f}]"
                  f" vs {median(b):.3f} [{min(b):.3f}, {max(b):.3f}]"
                  f" paired median ratio {median(ratios):.3f} wins {wins}/12")


if __name__ == "__main__":
    review(Path(sys.argv[1]).read_text())
