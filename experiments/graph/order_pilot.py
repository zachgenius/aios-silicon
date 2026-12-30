"""Controlled order reversals with the same token multiset per clue."""
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from random import Random
from statistics import median
import sys
from tempfile import TemporaryDirectory

from lexicon import prepare
from matching import Problem, require
from panel import build
from panel_bench import CONTROL, external
from reason import encode, verify, worker
from reverse_table import compile_lexicon, timed


def groups(split, rotation=0):
    raw = Path(__file__).with_name("ordering.txt").read_text().strip().split("\n\n")
    require(len(raw) == 24, "fixture size")
    for i in {"pilot": range(8), "test": range(8, 24)}[split]:
        pairs = [line.split("|") for line in raw[i].splitlines()]
        require(len(pairs) == len(dict(pairs)) == 4, "group shape")
        rng = Random(473+i)
        rng.shuffle(pairs)
        words = tuple(w for w, _ in pairs)
        words = words[rotation:] + words[:rotation]
        rng.shuffle(pairs)
        yield i, Problem(words, tuple(x for _, x in pairs)), tuple(w for w, _ in pairs)


def ordered(q, reverse=False):
    a = q.clues
    b = a[1:] + a[:1]
    if reverse:
        a, b = b, a
    return Problem(q.words, tuple(f"Pick {x} rather than {y}." for x, y in zip(a, b)))


def matched(t, a, b):
    for fn in (prepare, encode):
        left, right = fn(t, a)[0], fn(t, b)[0]
        require(all(Counter(x) == Counter(y) and x != y for x, y in zip(left, right)),
                "expected reordered token multisets")


def run(root, compiler, tmp):
    t = verify(root)
    fixtures = list(groups("pilot"))
    table = compile_lexicon(t, root, {w for _, q, _ in fixtures for w in q.words})
    cmds = {"native": [build(root, compiler, tmp)],
            "shared": [external(tmp), "shared", CONTROL]}
    with ExitStack() as stack:
        engines = {name: stack.enter_context(worker(cmd)) for name, cmd in cmds.items()}
        for method in ("reverse", "native", "shared"):
            timed(t, fixtures[0][1], method, table, engines)
            times = []
            hits = both = changed = 0
            for i, q, truth in fixtures:
                pair = ordered(q), ordered(q, True)
                matched(t, *pair)
                paths = []
                for item, target in zip(pair, (truth, truth[1:] + truth[:1])):
                    # Route the entire unresolved clause to full scoring.
                    answer, ms = timed(t, item, method, table, engines)
                    paths.append(tuple(q.words[j] for j in answer))
                    times.append(ms)
                    hits += paths[-1] == target
                    print(method, i, "truth", target, "prediction", paths[-1], "ms", round(ms, 4))
                changed += paths[0] != paths[1]
                both += paths == [truth, truth[1:] + truth[:1]]
            print(method, "exact/16", hits, "both/8", both, "changed", changed,
                  "median_ms", round(median(times), 4), "late", sum(x > 20 for x in times))
            if method == "reverse":
                require(changed == 0, "unexpected order sensitivity")


if __name__ == "__main__":
    with TemporaryDirectory(dir="build/capture") as tmp:
        run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(tmp).resolve())
