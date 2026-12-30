"""Compare slot decisions using the smaller scorer. Pilot only."""
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from context_cases import pairs
from context_factor import decide, factor, probe_ids
from lexicon import prepare, reverse
from matching import Problem, require, solve
from panel import build, packed
from reason import verify, worker
from reverse_table import compile_lexicon


def pilot(t, table, command, compact, samples):
    hits = []
    times = []
    seen = {}
    with worker(command) as p:
        for key, q, target in samples:
            start = perf_counter()
            split = factor(q.clues)
            if split is None:
                print("unfactored", key)
                continue
            side, margins = decide(packed(p, *probe_ids(t, split, compact)))
            clean = Problem(q.words, split.columns[side])
            scores = reverse(table, *prepare(t, clean))
            chosen = solve(scores, "exact")
            times.append((perf_counter()-start)*1000)
            hits.append(tuple(q.words[j] for j in chosen) == target)
            require(seen.setdefault(split.frame, (side, margins)) == (side, margins), "unstable probe")
    print("compact", compact, "depth", command[-1], "frames", len(seen), "coverage", len(hits),
          "exact/64", sum(hits), "warm_ms", round(median(times[1:]), 4),
          "by20", sum(hit and ms <= 20 for hit,ms in zip(hits,times)))
    for frame, (side, margins) in seen.items():
        print(frame, "selected", side, "margins", *(round(x, 4) for x in margins))


if __name__ == "__main__":
    root, compact, pkg = (Path(x).resolve() for x in sys.argv[1:])
    t = verify(root)
    samples = list(pairs("pilot"))
    table = compile_lexicon(t, root, {w for _,q,_ in samples for w in q.words})
    pilot(t, table, [pkg/"gpu/panel"], False, samples)
    with TemporaryDirectory(dir="build/capture") as tmp:
        exe = build(root, compact, Path(tmp).resolve(), compact=True, exits=True)
        for depth in (28, 24, 20, 16, 12):
            pilot(t, table, [exe, str(depth)], True, samples)
