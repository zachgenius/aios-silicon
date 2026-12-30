"""Independent enumeration for E39. No model or GPU required."""
from collections import Counter
from itertools import product
import sys

from qwen import check
from qwen_quant import trace, single
from qwen_reason import tasks


def review(path):
    lines = trace(path)
    check(single(lines, "E39 PASS") == "E39 PASS", "incomplete exact study")
    check(single(lines, "exact device=").endswith("width=32 requests=2032 submissions=1 waits=1"),
          "batch accounting")
    cases = [(a, t) for name in ("subsets", "reserve") for a, t, _ in tasks(name)]
    for values in ([1, 2, 4, 8, 16], [99]*5, [1]*5, [2, 3, 5, 7, 12]):
        cases.extend((values, t) for t in range(496))
    rows = [l for l in lines if l.startswith("exact,")]
    check(len(rows) == len(cases) == 2032, "incomplete sweep")
    counts = Counter()
    for i, ((a, t), row) in enumerate(zip(cases, rows)):
        masks = [m for m, bits in enumerate(product((0, 1), repeat=5))
                 if sum(x*b for x, b in zip(a, bits)) == t]
        expected = sum(1 << mask for mask in masks)
        check(row == f"exact,{i},{t},{expected:08x}", f"wrong bitset at {i}")
        if i < 48:
            check(len(masks) == 1, "nonunique frozen task")
        counts[len(masks)] += 1
    print("E39 matched 2032 queries, multiplicity counts", dict(sorted(counts.items())))


if __name__ == "__main__":
    review(sys.argv[1])
