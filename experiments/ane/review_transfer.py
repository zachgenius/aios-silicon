"""Recompute the retained E56 order summaries without invoking a device."""
from pathlib import Path
from transfer import DIGEST, ORDER, parse, require, stats


def audit(path):
    lines = Path(path).read_text().splitlines()
    require(lines[-1:] == ["Suite exit=0"] and lines.count("Clean working tree") == 1,
            "dirty or incomplete")
    require(lines.count("E56 fixture " + DIGEST) == 1, "wrong fixture")
    starts = [i for i, line in enumerate(lines) if line.startswith("E56 start ")]
    expected = [(1, b) for b in ORDER] + [(2, b) for b in ORDER[::-1]]
    require([lines[i] for i in starts] == [f"E56 start {n} {b}" for n,b in expected],
            "missing or reordered group")
    require(sum(line.startswith("phase ") for line in lines) == 90, "trial count")
    summaries = []
    totals = {}
    for i, (order, name) in zip(starts, expected):
        end = next(j for j in range(i+1,len(lines)) if lines[j].startswith("Device utilization %"))
        for pos in (i-2, end):
            for k, field in enumerate(("Device", "Renderer")):
                line = lines[pos+k]
                require(line.startswith(field+" utilization % ") and 0 <= int(line.split()[-1]) <= 100,
                        "missing utilization check")
        rows = parse(name, lines[i+1:end])
        values = stats(rows)
        summary = " ".join([f"summary {order} {name}", *(f"{m:.3f}/{peak:.3f}" for m,peak in values)])
        summaries.append(summary)
        totals[order,name] = values[-1][0]
    require(summaries == [l for l in lines if l.startswith("summary ")], "summary drift")
    for order in (1,2):
        gpu, ane = totals[order,"Metal"], totals[order,"ANE"]
        print(f"Order {order} Metal/ANE {gpu/ane:.3f} median gap_us {gpu-ane:.3f}")
    print("E56 reviewed 90 trials and six group summaries")


if __name__ == "__main__":
    audit("results/2026-12-23-transfer.txt")
