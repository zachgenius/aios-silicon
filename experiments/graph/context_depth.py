"""Full and partial residual scoring, pilot only. The first call includes startup."""
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from context_cases import pairs
from matching import require, solve
from panel import build, packed
from reason import encode, verify, worker


def measure(t, cmd, reference):
    rows, correct, times = [], [], []
    print("worker", cmd)
    with worker(cmd) as p:
        for key, q, truth in pairs("pilot"):
            start = perf_counter()
            scores = packed(p, *encode(t, q))
            path = solve(scores, "exact")
            ms = (perf_counter()-start)*1000
            rows.append(scores)
            correct.append(tuple(q.words[j] for j in path) == truth)
            times.append(ms)
    print("depth", cmd[-1], "correct/64", sum(correct), "first", round(times[0], 3),
          "warm_ms", round(median(times[1:]), 4), "by20", sum(c and x <= 20 for c,x in zip(correct,times)),
          "paths_equal", sum(solve(a, "exact") == solve(b, "exact") for a,b in zip(rows, reference)),
          "hit_pattern", "".join(str(int(x)) for x in correct))
    return rows


if __name__ == "__main__":
    root, compiler, pkg = (Path(x).resolve() for x in sys.argv[1:])
    t = verify(root)
    with TemporaryDirectory(dir="build/capture") as tmp:
        exe = build(root, compiler, Path(tmp).resolve(), exits=True)
        ref = measure(t, [pkg/"gpu/panel"], [])
        require(measure(t, [exe, "28"], ref) == ref, "full depth parity")
        print("PASS 1024 selected scores identical")
        for depth in (12, 16, 20, 24):
            measure(t, [exe, str(depth)], ref)
