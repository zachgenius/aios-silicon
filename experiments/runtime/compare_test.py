"""Compare direct and compiled preference on counterfactual values."""
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
from random import Random
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from comparison import check, preference, extreme, infer, apply
from fixtures import HELD

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"graph"))
from panel import packed
from panel_bench import external, CONTROL
from reason import verify, worker

VALUES = ((4, 9), (9, 4), (37, 16), (16, 37))


def references():
    rng = Random(492)
    for i in range(1000):
        values = {str(j): rng.randint(-30,30) for j in range(2+i%32)}
        for op in ("min", "max"):
            result = extreme(op, values)
            bound = sorted(values.values())[0 if op=="min" else -1]
            winners = sorted(k for k in values if values[k]==bound)
            check(result["winners"] == winners and result["value"]==bound and
                  (result["status"]=="tie")== (len(winners)>1), "ordered reference")
    for invalid in ({}, {"a":0}, {"a":1,"b":True}, {"a":None,"b":5}, {"a":10**10,"b":0}):
        try:
            extreme("min",invalid)
        except ValueError:
            continue
        raise AssertionError("invalid value")
    print("PASS 2000 exact operations, ties and invalid values")


def run(t, commands, rep):
    with ExitStack() as stack:
        procs = {}
        for name in list(commands)[::(-1 if rep else 1)]:
            tick = perf_counter()
            p = stack.enter_context(worker(commands[name]))
            packed(p, [[17]*40]*4, [35,36,37,38])
            print("startup", name, 1000*(perf_counter()-tick))
            procs[name] = p
        results = {k:[] for k in commands}
        for i, (q,unit,expected) in enumerate(HELD):
            truth = [int((b>a)==(expected=="max")) for a,b in VALUES]
            for name in list(commands)[::(-1 if (i+rep)%2 else 1)]:
                score = lambda x,y: packed(procs[name],x,y)
                record = dict(rep=rep, engine=name, index=i, question=q, unit=unit, truth=truth)
                for mode in (("compile","direct") if (i+rep)%2 else ("direct","compile")):
                    tick = perf_counter()
                    if mode=="direct":
                        rows = score(*preference(t,q,unit,VALUES))
                        record["direct"] = [int(row[1]>row[0]) for row in rows]
                    else:
                        rule = infer(t,score,q,unit)
                        record.update(rule)
                    record[mode+"_ms"] = 1000*(perf_counter()-tick)
                tick = perf_counter()
                solved = [apply(rule, {"A":a, "B":b}) for a,b in VALUES]
                record["prepared_ms"] = 1000*(perf_counter()-tick)
                record["prepared"] = [int(x["winners"][0]=="B") if "winners" in x else None for x in solved]
                results[name].append(record)
                print("trial", json.dumps(record))
        for name, records in results.items():
            print("intent", rep, name, dict(Counter(x["status"] for x in records)),
                  "compile median", median(x["compile_ms"] for x in records))
            for mode in ("direct","prepared"):
                total = [sum(a==b for a,b in zip(x[mode],x["truth"])) for x in records]
                ms = [x[mode+"_ms"] for x in records]
                print("summary", rep, name, mode, "correct/64", sum(total), "all4/16", total.count(4),
                      "correct_by20", sum(n for n,m in zip(total,ms) if m<=20), "median_ms", median(ms))


if __name__ == "__main__":
    references()
    root, pkg = (Path(x).resolve() for x in sys.argv[1:])
    t = verify(root)
    with TemporaryDirectory(dir="build/capture") as scratch:
        ext = external(Path(scratch).resolve())
        for rep in range(2):
            run(t, {"native":[pkg/"gpu/panel"], "shared":[ext,"shared",CONTROL]}, rep)
