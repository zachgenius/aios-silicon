"""Compile a fixed lexicon into reverse token evidence. The compiler never sees clues."""
from contextlib import ExitStack
from hashlib import sha256
from math import isfinite, sqrt
from pathlib import Path
from statistics import median
import struct
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from affinity import compile_tables
from lexicon import constraints, prepare, reverse
from matching import Problem, cases, evaluate, legal, require, solve
from panel import build, packed
from panel_bench import CONTROL, external
from panel_held import stress
from reason import VOCAB, encode, verify, worker


def compile_lexicon(t, root, words, control=None):
    require(len(words) <= 64, "lexicon worker bound")
    start = perf_counter()
    table = {}
    with worker(control or [root / "window", "scores"]) as p:
        for word in sorted(words):
            label = t.encode(" " + word, add_special_tokens=False).ids
            require(len(label) == 1 and label[0] not in table, "ambiguous key")
            prompt = (f'Consider the word "{word}". Think of its meaning, typical properties, '
                      'uses and close associations. List some closely related individual words in English.\n'
                      f'Words closely related to {word}:')
            ids = t.encode(prompt, add_special_tokens=False).ids
            require(32 <= len(ids) <= 64, "profile length")
            p.stdin.write(struct.pack(f"<II{len(ids)}I", len(ids), 1, *ids))
            p.stdin.flush()
            data = p.stdout.read(VOCAB*4)
            require(len(data) == VOCAB*4, "short profile")
            table[label[0]] = memoryview(data).cast("f")
    ms = (perf_counter() - start)*1000
    h = sha256()
    for key, row in table.items():
        h.update(struct.pack("<I", key))
        h.update(row)
    print("compile_ms", round(ms, 3), "labels", len(words), "bytes", len(words)*VOCAB*4,
          "table", h.hexdigest())
    return table


def normalize(rows):
    # Remove row and column offsets that are constant over all permutations.
    means = [sum(x)/4 for x in zip(*rows)]
    centered = [[v-m for v, m in zip(row, means)] for row in rows]
    centered = [[v-sum(row)/4 for v in row] for row in centered]
    norm = sqrt(sum(v*v for row in centered for v in row))
    require(isfinite(norm) and norm > 0, "no contrast")
    return [[v/norm for v in row] for row in centered]


def mixture(a, b):
    return [[x+y for x, y in zip(i, j)] for i, j in zip(normalize(a), normalize(b))]


def timed(t, q, method, table, engines):
    start = perf_counter()
    clean, banned = constraints(q)
    if method in ("reverse", "mixture", "input"):
        ids, keys = prepare(t, clean)
        if method != "input":
            scores = reverse(table, ids, keys)
        if method != "reverse":
            value = packed(engines["input"], ids, keys)
            scores = mixture(scores, value) if method == "mixture" else value
    else:
        scores = packed(engines[method], *encode(t, clean))
    answer = solve(scores, "exact", banned)
    require(legal(answer) and all(i != j for i, j in zip(answer, banned)), "constraint")
    return answer, (perf_counter()-start)*1000


def run(root, compiler, tmp, split, methods):
    t = verify(root)
    groups = list(cases(split))
    table = compile_lexicon(t, root, {w for _, q, _ in groups for w in q.words})
    cmds = {"input": compile_tables(root, tmp)("input")}
    if split == "fresh":
        cmds.update(native=[build(root, compiler, tmp)], shared=[external(tmp), "shared", CONTROL])
    for repeat in range(2):
        with ExitStack() as stack:
            engines = {name: stack.enter_context(worker(cmd)) for name, cmd in cmds.items()}
            for method in methods:
                timed(t, groups[0][1], method, table, engines)
            for variant in ("plain", "exclude"):
                results = []
                for k, (i, q, truth) in enumerate(cases(split, repeat)):
                    if variant == "exclude":
                        q = stress(i, q, truth)
                    offset = k % len(methods)
                    order = methods[offset:] + methods[:offset]
                    if repeat:
                        order = order[::-1]
                    print("round", repeat, variant, i, "truth", truth)
                    raw = {}
                    for name in order:
                        answer, ms = timed(t, q, name, table, engines)
                        print(name, answer, "ms %.5f" % ms)
                        raw[name] = (*evaluate(answer, truth), ms)
                    results.append(raw)
                print("summary", repeat, variant)
                for name in methods:
                    valid, exact, hits, times = zip(*(r[name] for r in results))
                    print(name, "legal/exact/items", sum(valid), sum(exact), sum(hits),
                          "by20", sum(x and ms <= 20 for x, ms in zip(exact, times)),
                          "median %.5f max %.5f" % (median(times), max(times)))


if __name__ == "__main__":
    root, compiler = (Path(x).resolve() for x in sys.argv[1:3])
    with TemporaryDirectory(dir="build/capture") as tmp:
        if sys.argv[3:] == ["fresh"]:
            run(root, compiler, Path(tmp).resolve(), "fresh", ["input", "reverse", "native", "shared"])
        else:
            require(len(sys.argv) == 3, "arguments")
            run(root, compiler, Path(tmp).resolve(), "pilot", ["input", "reverse", "mixture"])
