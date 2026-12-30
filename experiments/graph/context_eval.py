"""Two matched evaluation orders. No fixture module is loaded by the runtime."""
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import mean, median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from assignment_router import reason
from context_cases import pairs, fixtures
from context_router import Context
from matching import require
from order_bench import ENGINES
from panel import build, packed
from panel_bench import CONTROL, external
from reason import verify, worker
from reverse_table import compile_lexicon

MODES = ("direct", "reuse", "short")


def summary(records):
    for name in ENGINES:
        for mode in MODES:
            group = [x for x in records if x["name"] == name and x["mode"] == mode]
            require(len(group) == 128 == len({tuple(x["key"]) for x in group}), "coverage")
            times = [x["ms"] for x in group]
            fields = [sum(x["ok"] for x in group if x["key"][1] == j) for j in range(4)]
            correct = {tuple(x["key"]) for x in group if x["ok"]}
            both = sum((i,j,0) in correct and (i,j,1) in correct for i in range(16) for j in range(4))
            print("summary", name, mode, "exact", len(correct), "both", both,
                  "by20", sum(x["ok"] and x["ms"] <= 20 for x in group),
                  "late", sum(ms > 20 for ms in times), "per_form", fields,
                  "median/mean/max", *(round(fn(times), 4) for fn in (median,mean,max)),
                  "routes", dict(Counter(x["route"] for x in group)))


def evaluate(t, commands, tables, repeat):
    data = list(pairs("test", repeat))
    records = []
    scorers = {}
    def scorer(name, short):
        return lambda x, y: packed(scorers[name, short], x, y)
    contexts = {}
    for name in ENGINES:
        contexts[name, "reuse"] = Context(t, scorer(name, False))
        contexts[name, "short"] = Context(t, scorer(name, True), compact=True, limit=0)

    for start in range(0, len(data), 16):
        with ExitStack() as stack:
            for key in list(commands)[::(-1 if repeat else 1)]:
                tick = perf_counter()
                p = stack.enter_context(worker(commands[key]))
                # Warm unrelated tokens. No test frame enters a cache.
                packed(p, [[17]* (10 if key[1] else 40)]*4, [35, 36, 37, 38])
                print("startup", repeat, start, *key, round((perf_counter()-tick)*1000, 3))
                scorers[key] = p
            for index, (key, q, target) in enumerate(data[start:start+16]):
                order = [(n, m) for m in MODES for n in ENGINES]
                pivot = (start + index) % len(order)
                order = order[pivot:] + order[:pivot]
                if repeat:
                    order.reverse()
                for name, mode in order:
                    ctx = contexts.get((name, mode))
                    before = ctx.probes if ctx else 0
                    tick = perf_counter()
                    ans = reason(t, tables[name], q, scorer=scorer(name, False), context=ctx)
                    ms = (perf_counter()-tick)*1000
                    records.append(dict(key=key, name=name, mode=mode, route=ans.route,
                                        status=ans.status, probe=bool(ctx and ctx.probes > before),
                                        answer=ans.answer, truth=target, ok=ans.answer == target, ms=ms))
        print("complete", repeat, start+16)
    for row in records:
        print("trial", repeat, json.dumps(row, separators=(",", ":")))
    for key, ctx in contexts.items():
        print("context", *key, "probes/hits/uncertain", ctx.probes, ctx.hits, ctx.uncertain)
    summary(records)


if __name__ == "__main__":
    root, compact, pkg = (Path(x).resolve() for x in sys.argv[1:])
    t = verify(root)
    with TemporaryDirectory(dir="build/capture") as scratch:
        tmp = Path(scratch).resolve()
        ext = external(tmp)
        short = build(root, compact, tmp, compact=True, exits=True)
        commands = {("native", False): [pkg/"gpu/panel"], ("shared", False): [ext, "shared", CONTROL],
                    ("native", True): [short, "20"], ("shared", True): [ext, "shared", CONTROL]}
        require(len({w for _,q,_ in fixtures("test") for w in q.words}) == 64, "64 labels")
        for repeat in range(2):
            tables = {}
            for name in ENGINES[::(-1 if repeat else 1)]:
                print("profiles", repeat, name)
                tables[name] = compile_lexicon(t, root, {w for _,q,_ in fixtures("test") for w in q.words},
                                              None if name == "native" else [ext, "profile", CONTROL])
            evaluate(t, commands, tables, repeat)
