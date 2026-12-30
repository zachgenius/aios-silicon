"""Counterbalanced whole-request costs. No answer or prompt cache between trials."""
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import mean, median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from assignment_router import reason
from matching import require
from order_cases import suite
from order_pilot import groups, matched, ordered
from panel import build, packed
from panel_bench import CONTROL, external
from reason import verify, worker
from reverse_table import compile_lexicon

POLICIES = ("symbolic", "table", "route", "full")
ENGINES = ("native", "shared")


def summary(records):
    for engine in ENGINES:
        for policy in POLICIES:
            group = [x for x in records if x["engine"] == engine and x["policy"] == policy]
            times = [x["ms"] for x in group]
            successes = {(x["i"], x["kind"]) for x in group if x["ok"]}
            counts = {k: sum(x["ok"] for x in group if x["kind"] == k)
                      for k in sorted({x["kind"] for x in group})}
            pairs = [sum((i, a) in successes and (i, b) in successes for i in range(8, 24))
                     for a, b in (("pick", "reverse"), ("ab", "ba"))]
            bad = sum(x["status"] == "ok" and not x["ok"] for x in group)
            missing = sum(x["status"] != "ok" for x in group)
            require(len(group) == len(successes) + bad + missing == 96, "accounting")
            print("summary", engine, policy, "exact", len(successes), "wrong", bad,
                  "abstained", missing, "late", sum(v > 20 for v in times),
                  "by20", sum(x["ok"] and x["ms"] <= 20 for x in group),
                  "median/mean/max", *(round(fn(times), 4) for fn in (median, mean, max)),
                  "pairs", pairs, "hits", counts, "routes", dict(Counter(x["route"] for x in group)))
    for policy in POLICIES:
        def answers(engine):
            return {(x["i"], x["kind"]): x["answer"] for x in records
                    if x["engine"] == engine and x["policy"] == policy and x["status"] == "ok"}
        a, b = map(answers, ENGINES)
        both = a.keys() & b.keys()
        print("common", policy, len(both), "same", sum(a[k] == b[k] for k in both))


def bench(t, tables, commands, repeat):
    records = []
    sample = next(groups("pilot"))[1]
    problems = list(groups("test", repeat))
    for start in range(0, 16, 8):
        with ExitStack() as stack:
            engines = {}
            for name in ENGINES[::(-1 if repeat else 1)]:
                tick = perf_counter()
                p = stack.enter_context(worker(commands[name]))
                engines[name] = lambda x, y, p=p: packed(p, x, y)
                warm = reason(t, tables[name], sample, policy="full", scorer=engines[name])
                require(warm.route == "decoder", "cold launch")
                print("first_request_ms", name, round((perf_counter()-tick)*1000, 3))
            for i, q, truth in problems[start:start+8]:
                matched(t, ordered(q), ordered(q, True))
                for k, (variant, query, steps, target) in enumerate(suite(q, truth)):
                    order = [(name, policy) for policy in POLICIES for name in ENGINES]
                    if (i + k) % 2:
                        order = order[::-1]
                    offset = (i + k) % len(order)
                    order = order[offset:] + order[:offset]
                    if repeat:
                        order.reverse()
                    for name, policy in order:
                        tick = perf_counter()
                        ans = reason(t, tables[name], query, steps, policy, engines[name])
                        ms = (perf_counter()-tick)*1000
                        require(ans.paths > 1, "trivial case")
                        # The grammar may reject a choice even in a structured group.
                        # Count the actual fallback or abstention, never discard a request.
                        records.append(dict(i=i, kind=variant, engine=name, policy=policy,
                                            route=ans.route, status=ans.status, paths=ans.paths,
                                            answer=ans.answer, truth=target, ok=ans.answer == target, ms=ms))
    for row in records:
        print("trial", repeat, json.dumps(row, separators=(",", ":")))
    print("order", repeat)
    summary(records)


def setup(root, compiler, tmp):
    t = verify(root)
    other = external(tmp)
    native = build(root, compiler, tmp)
    return t, {"native": [native], "shared": [other, "shared", CONTROL]}


def profiles(t, root, commands, repeat):
    words = {w for _, q, _ in groups("test") for w in q.words}
    require(len(words) == 64, "lexicon")
    tables = {}
    for name in ENGINES[::(-1 if repeat else 1)]:
        cmd = None if name == "native" else [commands[name][0], "profile", CONTROL]
        print("offline", name)
        tables[name] = compile_lexicon(t, root, words, cmd)
    return tables


if __name__ == "__main__":
    root, compiler = (Path(x).resolve() for x in sys.argv[1:])
    with TemporaryDirectory(dir="build/capture") as tmp:
        t, commands = setup(root, compiler, Path(tmp).resolve())
        for repeat in range(2):
            bench(t, profiles(t, root, commands, repeat), commands, repeat)
