"""Review source trials, isolate component errors and estimate startup sensitivity."""
from collections import defaultdict
import json
from math import ceil
from pathlib import Path
from statistics import mean
import sys

from context_cases import fixtures, pairs
from lexicon import Lexicon, prepare, reverse
from matching import Problem, require, solve
from reason import digest


def audit(path, pkg):
    print("source trace", digest(path))
    lines = path.read_text().splitlines()
    require(lines[-1] == "Suite exit=0" and "Clean working tree" in lines, "trace")
    results, startup, costs = defaultdict(list), defaultdict(list), {}
    for line in lines:
        fields = line.split()
        if line.startswith("profiles "):
            _, rep, engine = fields
        if line.startswith("compile_ms "):
            costs[int(rep), engine] = float(fields[1])
        if line.startswith("startup "):
            _, r, _, name, short, ms = fields
            startup[int(r), name, short == "True"].append(float(ms))
        if line.startswith("trial "):
            _, r, raw = line.split(" ", 2)
            x = json.loads(raw)
            results[int(r), x["name"], x["mode"]].append(x)
    require(len(results) == 12 and len(costs) == 4, "matrix")
    lex = Lexicon(pkg/"answers.zip")
    for r in range(2):
        fixtures_by_key = {key:(q, truth) for key,q,truth in pairs("test",r)}
        ideal = {}
        originals = {i:(q, truth) for i,q,truth in fixtures("test", r)}
        for key, (q, truth) in fixtures_by_key.items():
            # Evaluation only. Estimate evidence errors even if extraction failed.
            original, labels = originals[key[0]]
            mapping = dict(zip(labels, original.clues))
            selected = Problem(q.words, tuple(mapping[y] for y in truth))
            rows = reverse(lex.rows, *prepare(lex.tokenizer, selected))
            ideal[key] = tuple(q.words[i] for i in solve(rows, "exact"))
        print("known role, native table", sum(ideal[k] == v[1] for k,v in fixtures_by_key.items()), "of 128")
        for name in ("native", "shared"):
            for mode in ("direct", "reuse", "short"):
                rows = results[r,name,mode]
                require(len(rows) == 128 and {tuple(x["key"]) for x in rows} == fixtures_by_key.keys(), "coverage")
                for x in rows:
                    k = tuple(x["key"])
                    q, truth = fixtures_by_key[k]
                    require(tuple(x["truth"]) == truth and (tuple(x["answer"]) == truth) == x["ok"]
                            and 0 < x["ms"] < 10000, "grade")
                    if x["status"] == "ok":
                        require(sorted(x["answer"]) == sorted(q.words), "invalid permutation")
                for j in range(4):
                    form = [x for x in rows if x["key"][1] == j]
                    if name == "native":
                        print("form", r, mode, j, "exact", sum(x["ok"] for x in form), "same_as_ideal",
                              sum(tuple(x["answer"]) == ideal[tuple(x["key"])] for x in form),
                              "probes", sum(x["probe"] for x in form))
                print(r, name, mode, "exact", sum(x["ok"] for x in rows),
                      "by20", sum(x["ok"] and x["ms"] <= 20 for x in rows),
                      "unresolved", sum(x["status"] != "ok" for x in rows),
                      "probe_calls", sum(x["probe"] for x in rows),
                      "direct_calls", sum(x["route"] == "decoder" for x in rows))
                # Charge each 64-call worker lifetime an extra measured
                # process launch including an unrelated warm-up call.
                full_warm = mean(startup[r,name,False])
                short_warm = mean(startup[r,name,True])
                amortized = {}
                for count in (1, 16, 128, 1024):
                    total = 0 if mode == "direct" else costs[r,name]
                    full_calls = short_calls = 0
                    for i in range(count):
                        x = rows[i%len(rows)]
                        if mode == "reuse" and i>=128 and x["probe"]:
                            # Replace first-touch samples with measured hits of the same form.
                            x = next(y for y in rows if y["key"][1] == x["key"][1] and not y["probe"])
                        total += x["ms"]
                        full_calls += int(x["route"] == "decoder") + int(x["probe"] and mode != "short")
                        short_calls += int(x["probe"] and mode == "short")
                    total += ceil(full_calls/64)*full_warm + ceil(short_calls/64)*short_warm
                    amortized[count] = round(total/count, 3)
                print("projected_ms_per_request", amortized)
    print("PASS 1536 requests, exact keys and independent grades")


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
