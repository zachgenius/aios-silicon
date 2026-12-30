"""E465. Remove candidate text from prefill. Compare the same short prompts across engines."""
from contextlib import ExitStack
from math import dist
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory

from matching import cases, evaluate, require, solve
from panel import build, packed
from panel_bench import external, CONTROL, summarize
from reason import encode, serial, trial, verify, worker


def queries(t, q):
    prompts = [t.encode(clue + " The answer is", add_special_tokens=False).ids for clue in q.clues]
    options = [t.encode(" " + w, add_special_tokens=False).ids for w in q.words]
    require(all(len(x) == 1 for x in options), "single-token options")
    require(all(0 < len(x) <= 16 for x in prompts), "short prompt length")
    return prompts, [x[0] for x in options]


def check_short(t, root, exe, groups):
    worst = 0
    with worker([root / "window", "scores"]) as ref, worker([exe]) as panel:
        require(len(groups) <= 16, "worker limit")
        for i, q, _ in groups:
            prompts, options = queries(t, q)
            expected = serial(ref, prompts, options)
            got = packed(panel, prompts, options)
            delta = max(dist(x, y) / max(1e-12, dist(x, [0]*4)) for x, y in zip(expected, got))
            print("verify", i, "lengths", *map(len, prompts), "max_relative", delta)
            require(delta <= 1e-4 and solve(got, "exact") == solve(expected, "exact"), "score parity")
            worst = max(worst, delta)
            other = packed(panel, prompts[::-1], options[::-1], pad=4242)
            require(other == [row[::-1] for row in got[::-1]], "segment isolation")
            changed = packed(panel, [[0]*16] + prompts[1:], options)
            require(changed[1:] == got[1:], "neighbor contamination")
    print("independent scores", len(groups)*16, "worst row relative L2", worst)


def compare(t, exe, other, split):
    cmds = {"native": [exe], "batch": [other, "batch", CONTROL],
            "shared": [other, "shared", CONTROL], "original": [other, "shared", CONTROL]}
    sample = next(cases("pilot"))[1]
    history = {}
    for repeat in range(2):
        with ExitStack() as stack:
            engines = {name: stack.enter_context(worker(cmd)) for name, cmd in cmds.items()}

            def run(name, q):
                return trial(t, q, lambda x, y: packed(engines[name], x, y),
                             encode if name == "original" else queries)

            for name in cmds:
                run(name, sample)
            results = []
            for k, (i, q, truth) in enumerate(cases(split, repeat)):
                order = list(cmds)
                order = order[k % len(order):] + order[:k % len(order)]
                if repeat:
                    order.reverse()
                raw = {name: run(name, q) for name in order}
                print("round", repeat, "case", i, "truth", truth)
                for name in order:
                    rows, path, ms, neural = raw[name]
                    print(name, path, "ms %.4f score %.4f" % (ms, neural))
                answer = tuple(q.words[j] for j in raw["native"][1])
                if repeat:
                    require(history[i] == answer, "candidate rotation changed answer")
                history[i] = answer
                results.append((truth, raw))
        summarize(results, list(cmds))
        for name in cmds:
            hits = sum(raw[name][1] == truth and raw[name][2] <= 20 for truth, raw in results)
            ratios = [raw[name][2] / raw["native"][2] for _, raw in results]
            print(name, "correct_by_20ms", hits, "median paired ratio to native %.3f" % median(ratios))


if __name__ == "__main__":
    root, compiler = (Path(x).resolve() for x in sys.argv[1:3])
    split = sys.argv[3]
    require(split in ("pilot", "held"), "split")
    t = verify(root)
    with TemporaryDirectory(dir="build/capture") as tmp:
        tmp = Path(tmp).resolve()
        exe = build(root, compiler, tmp, compact=True)
        check_short(t, root, exe, list(cases(split)))
        compare(t, exe, external(tmp), split)
