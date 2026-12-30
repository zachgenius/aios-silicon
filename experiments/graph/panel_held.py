"""E467. Timed held-out assignments, rotated labels and a negation stress test."""
from contextlib import ExitStack
from pathlib import Path
from random import Random
from statistics import median
from tempfile import TemporaryDirectory
import sys

from affinity import compile_tables
from lexicon import prepare
from matching import Problem, cases, evaluate, require, solve
from panel import build, packed
from panel_bench import CONTROL, external, summarize
from reason import encode, trial, verify, worker


def stress(i, q, truth):
    # Fixture generation only. Draw an incorrect candidate independently per clue.
    rng = Random(467+i)
    clues = []
    for clue, correct in zip(q.clues, truth):
        other = rng.choice(sorted(w for j, w in enumerate(q.words) if j != correct))
        clues.append(f"Exclude {other}. {clue}")
    return Problem(q.words, tuple(clues))


def report(results, names):
    summarize(results, names)
    for name in names:
        wins = [raw[name][2] / raw["table"][2] for _, raw in results]
        hits = sum(raw[name][1] == truth and raw[name][2] <= 20 for truth, raw in results)
        print(name, "correct_by_20ms", hits, "paired_ms_ratio_to_table %.2f" % median(wins),
              "table_faster", sum(r > 1 for r in wins))


def run(t, commands, split="held"):
    reference = {}
    for repeat in range(2):
        with ExitStack() as stack:
            engines = {name: stack.enter_context(worker(cmd)) for name, cmd in commands.items()}

            def one(name, q):
                return trial(t, q, lambda x, y: packed(engines[name], x, y),
                             prepare if name == "table" else encode)

            for name in commands:
                one(name, next(cases("pilot"))[1])
            for variant in ("plain", "negated"):
                results = []
                for k, (i, q, truth) in enumerate(cases(split, repeat)):
                    if variant == "negated":
                        q = stress(i, q, truth)
                    order = list(commands)
                    offset = k % len(order)
                    order = order[offset:] + order[:offset]
                    if repeat:
                        order.reverse()
                    raw = {name: one(name, q) for name in order}
                    print("round", repeat, variant, i, "truth", truth)
                    for name in order:
                        rows, path, ms, neural = raw[name]
                        print(name, path, "ms %.4f scoring %.4f" % (ms, neural))
                        if name == "table":
                            key = (i, variant)
                            answer = tuple(q.words[j] for j in path)
                            if repeat:
                                require(answer == reference[key], "rotation changed table answer")
                            reference[key] = answer
                    results.append((truth, raw))
                print("summary", repeat, variant)
                report(results, list(commands))


def commands(root, compiler, tmp):
    native = build(root, compiler, tmp)
    other = external(tmp)
    table = compile_tables(root, tmp)
    return {"table": table("input"), "native": [native], "shared": [other, "shared", CONTROL],
            "batch": [other, "batch", CONTROL]}


if __name__ == "__main__":
    root, compiler = (Path(x).resolve() for x in sys.argv[1:])
    t = verify(root)
    with TemporaryDirectory(dir="build/capture") as tmp:
        run(t, commands(root, compiler, Path(tmp).resolve()))
