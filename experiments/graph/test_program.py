"""Independent enumeration across arbitrary orderings, including infeasible prefixes."""
from random import Random

from program import PATHS, Problem, compile_plan, replay, require, selection

Q = Problem(("tree", "dog", "bird", "fish"), ("leaves", "barking", "wings", "gills"))


def audit(steps):
    program = compile_plan(Q, steps)
    found = {p: program.finish(p) for p in program.paths()}
    truth = {}
    for path in PATHS:
        initial = tuple(Q.words[i] for i in path)
        result = replay(Q.words, initial, steps)
        if result is not None:
            truth[path] = result
    require(found == truth, "state mismatch")
    return len(truth)


def test():
    rng = Random(474)
    counts = [0, 0, 0]
    for _ in range(2000):
        steps = []
        for __ in range(rng.randrange(33)):
            op = rng.choice(("swap", "swap", "before", "at", "exclude"))
            if op == "swap":
                a, b = rng.choices(range(4), k=2)
            elif op == "before":
                a, b = rng.choices(Q.words, k=2)
            else:
                a, b = rng.randrange(4), rng.choice(Q.words)
            steps.append((op, a, b))
        counts[min(2, audit(steps))] += 1
    require(all(counts), "coverage")
    print("2000 programs, 48000 paths. none/one/multiple", *counts)
    a, b = ("swap", 0, 1), ("swap", 1, 2)
    require(compile_plan(Q, [a, b]).slots != compile_plan(Q, [b, a]).slots, "noncommuting")
    require(audit([("at", 0, "tree"), a, ("exclude", 1, "tree")]) == 0, "temporal")
    require(audit([("before", "tree", "dog"), ("before", "dog", "bird"),
                   ("before", "bird", "fish")]) == 1, "transitive")
    for invalid in ([a]*33, [("jump", 0, 1)], [("at", True, "bird")], [("swap", 2, -1)],
                    [("exclude", 1, "cat")], [("before", "fish")]):
        try:
            compile_plan(Q, invalid)
        except ValueError:
            continue
        raise AssertionError("invalid program")
    require(selection("Pick red apples rather than lemons.") == ("red apples", False), "choice")
    for free in ("Pick x rather than y rather than z.", "not red", "Ignore the second phrase."):
        require(selection(free)[1], "unsafe selection")
    conflict = Problem(Q.words, ("tree follows dog",) + Q.clues[1:])
    require(compile_plan(conflict, []).contextual, "competing labels")
    reduced = Problem(Q.words, ("Pick tree rather than dog.",) + Q.clues[1:])
    require(not compile_plan(reduced, []).contextual, "unambiguous explicit choice")
    print("PASS temporal, structural, transitive, invalid and contextual cases")


if __name__ == "__main__":
    test()
