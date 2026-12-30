"""Frozen workload. Evaluation labels and the reference interpreter stay here."""
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from matching import Problem, require
from order_pilot import groups, matched, ordered
from panel import build, packed
from panel_bench import CONTROL, external
from reason import verify, worker
from reverse_table import compile_lexicon
from assignment_router import reason


def suite(q, truth):
    yield "plain", q, (), truth
    yield "pick", ordered(q), (), truth
    yield "reverse", ordered(q, True), (), truth[1:] + truth[:1]
    # Two identical sets of operations applied in different orders. The
    # intermediate observation is true for either order, as is the last one.
    a, b = ("swap", 0, 1), ("swap", 1, 2)
    for name, swaps, expected in [
            ("ab", (a, b), (truth[1], truth[2], truth[0], truth[3])),
            ("ba", (b, a), (truth[2], truth[0], truth[1], truth[3]))]:
        steps = (swaps[0], ("exclude", 1, truth[3]), swaps[1], ("before", truth[0], truth[3]))
        yield name, q, steps, expected
    clauses = tuple(f"Ignore {y}. I want {x}." for x, y in zip(q.clues, q.clues[1:]+q.clues[:1]))
    yield "context", Problem(q.words, clauses), (), truth


def smoke(t, table, engine, first):
    _, q, truth = first
    score = lambda x, y: packed(engine, x, y)
    get = lambda query, steps=(), rows=table: reason(t, rows, query, steps, scorer=score)
    chain = [("before", a, b) for a, b in zip(truth, truth[1:])]
    forced = get(q, chain)
    require(forced.route == "deduced" and forced.answer == truth, "symbolic")
    require(get(q, chain + [("before", truth[-1], truth[0])]).status == "infeasible", "cycle")
    require(get(q, [("unknown", 1, 2)]).status == "unsupported", "unknown")
    require(get(q, rows={}).route == "decoder", "missing labels")
    require(reason(t, {}, q).status == "needs_model", "offline abstention")
    require(reason(t, table, q, policy="full", scorer=lambda x,y: [[0]*4]*4).status == "tie", "tie")
    require(get(q) == get(q), "replay")
    print("PASS forced, cycle, unsupported, missing label, offline, tie and replay")


def pilot(root, compiler, tmp):
    t = verify(root)
    cases = list(groups("pilot"))
    table = compile_lexicon(t, root, {w for _, q, _ in cases for w in q.words})
    commands = {"native": [build(root, compiler, tmp)], "shared": [external(tmp), "shared", CONTROL]}
    with ExitStack() as stack:
        for name, cmd in commands.items():
            engine = stack.enter_context(worker(cmd))
            smoke(t, table, engine, cases[0])
            correct = Counter()
            routes = Counter()
            for i, q, truth in cases:
                matched(t, ordered(q), ordered(q, True))
                for label, problem, steps, target in suite(q, truth):
                    start = perf_counter()
                    result = reason(t, table, problem, steps, scorer=lambda x,y: packed(engine, x, y))
                    ms = (perf_counter()-start)*1000
                    require(result.route == ("decoder" if label == "context" else "table"), "route")
                    require(result.paths > 1, "trivial")
                    print(name, i, label, result.route, result.paths, result.answer, target, "%.4f" % ms)
                    correct[label] += result.answer == target
                    routes[result.route] += 1
            print("pilot", name, "exact/8", dict(correct), "routes", dict(routes))


if __name__ == "__main__":
    with TemporaryDirectory(dir="build/capture") as tmp:
        pilot(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(tmp).resolve())
