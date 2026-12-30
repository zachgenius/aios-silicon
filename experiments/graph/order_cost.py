"""Audit complete E476 trials. Project reuse using uniform cyclic start offsets."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
import sys

from matching import require
from order_bench import ENGINES, POLICIES
from order_cases import suite
from order_pilot import groups
from program import replay
from reason import digest


def project(trials, start, build, n):
    # Average every possible starting point. A new worker handles at most
    # 64 model calls. Replace the first of those times with measured startup.
    size = len(trials)
    first = [0]
    for row in trials * 2:
        first.append(first[-1] + (row["route"] == "decoder"))
    calls = [first[size]*(n//size) + first[i+n%size]-first[i] for i in range(size)]
    warm = mean(x["ms"] for x in trials)
    model = [x["ms"] for x in trials if x["route"] == "decoder"]
    penalty = start - mean(model) if model else 0
    launches = mean((c+63)//64 for c in calls)
    return (build+penalty*launches)/n + warm


def audit(path):
    print("trace", digest(path))
    records = defaultdict(list)
    costs = defaultdict(list)
    cold = defaultdict(list)
    lines = path.read_text().splitlines()
    require(lines[-1] == "Suite exit=0" and "Clean working tree" in lines, "source trace")
    for line in lines:
        if line.startswith("offline "):
            engine = line.split()[1]
        if line.startswith("compile_ms "):
            costs[engine].append(float(line.split()[1]))
        if line.startswith("first_request_ms "):
            _, name, ms = line.split()
            cold[name].append(float(ms))
        if line.startswith("trial "):
            _, rep, text = line.split(" ", 2)
            row = json.loads(text)
            records[int(rep), row["engine"], row["policy"]].append(row)
    require(sum(map(len, records.values())) == 1536, "trial count")
    for rep in range(2):
        fixtures = {(i, kind): (problem, steps, target)
                    for i, q, truth in groups("test", rep)
                    for kind, problem, steps, target in suite(q, truth)}
        for name in ENGINES:
            require(len(cold[name]) == 4 and len(costs[name]) == 2, "setup count")
            start = mean(cold[name][2*rep:2*rep+2])
            print("repeat", rep, name, "startup_ms", start, "profile_ms", costs[name][rep])
            for policy in POLICIES:
                trials = records[rep, name, policy]
                pairs = {(x["i"], x["kind"]) for x in trials}
                require(pairs == fixtures.keys() and len(trials) == 96, "coverage")
                for x in trials:
                    problem, steps, target = fixtures[x["i"], x["kind"]]
                    answer = tuple(x["answer"])
                    require(tuple(x["truth"]) == target and x["ok"] == (answer == target)
                            and 0 < x["ms"] < 60000, "trial")
                    if x["status"] == "ok":
                        initial = list(answer)
                        for op, a, b in reversed(steps):
                            if op == "swap":
                                initial[a], initial[b] = initial[b], initial[a]
                        require(replay(problem.words, initial, steps) == answer, "reported path")
                    else:
                        require(not answer, "abstention")
                if policy == "symbolic":
                    continue
                setup = 0 if policy == "full" else costs[name][rep]
                sizes = (1, 10, 100, 1000, 10000)
                print(policy, "exact", sum(x["ok"] for x in trials),
                      "on_time", sum(x["ok"] and x["ms"] <= 20 for x in trials),
                      "projected_ms_per_request", dict(zip(sizes, [
                          round(project(trials, start, setup, n), 3) for n in sizes])))
    print("PASS all 1536 trials, 16 unique groups, six variants, two rotations")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
