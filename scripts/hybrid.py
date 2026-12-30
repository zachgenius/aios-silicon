"""Audit E19 DFS state, work, balanced timings and paired deadline results."""
import csv
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median
import sys

from search import ALPHABET, check

POLICIES = ("symbolic", "neural", "hybrid")
ORDERS = ("012", "120", "201", "210", "021", "102")
FULL = 4352
LIMITS = (8, 16, 32, FULL)
DEADLINES = (500, 1000, 2000, 5000)
WORDS = (
    (385, 328, 405, 394, 261, 376, 393, 374),
    (403, 407, 261, 378, 326, 286, 399, 393),
    (338, 286, 399, 393, 267, 337, 335, 317),
    (405, 269, 317, 337, 335, 261, 370, 374),
)


def replay(graph, row):
    goal, edges, ids = graph
    path = []
    pending = [set(range(8)) - {goal}]
    scores, prefixes = set(), set()
    pops = 0
    policy = row["policy"]

    def legal(options, depth):
        available = options.difference(path)
        return available & {goal} if depth == 7 else available - {goal}

    check(0 < len(row["history"]) == row["visits"] <= row["limit"], "invalid visit count")
    for char in row["history"]:
        depth, v = divmod(ALPHABET.index(char), 8)
        check(len(path) == depth and v in pending[-1], "illegal descent or rollback")
        choices = pending[-1]
        ranks = {j: len(legal(edges[j], depth+1)) or 9 for j in choices}
        if policy != "neural":
            check(ranks[v] == min(ranks.values()), "degree ordering violated")
        if policy == "symbolic":
            check(v == min(choices, key=lambda j: (ranks[j], j)), "incorrect slot tie break")
        elif ((policy == "neural" and len(choices) > 1) or
              (policy == "hybrid" and len(set(ranks.values())) < len(choices))):
            scores.add(tuple(path))
            prefixes.update(tuple(path[:j]) for j in range(depth+1))
        choices.remove(v)
        path.append(v)
        pending.append(legal(edges[v], depth+1))
        while 0 < len(path) < 8 and not pending[-1]:
            path.pop()
            pending.pop()
            pops += 1
    solved = len(path) == 8
    check(row["status"] == ("solved" if solved else "budget"), "bad outcome")
    check(solved or (row["visits"] == row["limit"] < FULL and pending[-1]), "bad budget stop")
    check((row["checks"], row["pops"], row["scores"], row["steps"]) ==
          (int(solved), pops, len(scores), len(prefixes)), "inconsistent work")
    check(0 <= float(row["rel_L2"]) < 1e-4, "invalid replay error")
    return tuple(ids[j] for j in path) if solved else None


def parse(lines):
    graphs, rows, timings = {}, {}, {}
    for line in lines:
        if line.startswith("hgraph,"):
            case, shuffle, goal, *fields = map(int, line.split(",")[1:])
            check(len(fields) == 16 and (case, shuffle) not in graphs, "bad graph record")
            edges = []
            for v, mask in enumerate(fields[:8]):
                adj = {j for j in range(8) if mask & (1 << j)}
                check(0 < mask < 256 and v not in adj and len(adj) == 3, "bad degree")
                edges.append(adj)
            ids = fields[8:]
            check(sorted(ids) == sorted(WORDS[case % 4]), "word set changed")
            graphs[case, shuffle] = goal, edges, ids
    check(set(graphs) == set(product(range(32), range(2))), "incomplete graph set")
    for case in range(32):
        goal, edges, ids = graphs[case, 0]
        ring = [ids.index(word) for word in WORDS[case % 4]]
        check(ring[-1] == goal and all(ring[i] in edges[ring[i-1]] for i in range(8)),
              "planted solution missing")
        check(graphs[case, 1][:2] == (goal, edges), "label control changed graph")
    for row in csv.DictReader(x for x in lines if x.startswith("hpath,")):
        for col in "case shuffle limit visits pops checks scores steps".split():
            row[col] = int(row[col])
        key = row["case"], row["shuffle"], row["limit"], row["policy"]
        check(key not in rows, "duplicate traversal")
        row["answer"] = replay(graphs[key[:2]], row)
        rows[key] = row
    check(set(rows) == set(product(range(32), range(2), LIMITS, POLICIES)), "missing traversal")
    for (case, shuffle, limit, p), row in rows.items():
        check(row["history"] == rows[case, shuffle, FULL, p]["history"][:limit], "prefix drift")
        if p == "symbolic":
            check(row["history"] == rows[case, 0, limit, p]["history"], "labels affected symbolic DFS")
    for row in csv.DictReader(x for x in lines if x.startswith("hclock,")):
        case, shuffle, trial, slot = (int(row[k]) for k in ("case", "shuffle", "round", "slot"))
        check(0 <= slot < 3 and row["policy"] == POLICIES[int(ORDERS[(trial+case+shuffle) % 6][slot])],
              "wrong timing order")
        key = case, shuffle, trial, row["policy"]
        us = float(row["wall_us"]), float(row["gpu_us"])
        check(key not in timings and all(0 < t and isfinite(t) for t in us), "bad time or duplicate")
        timings[key] = us
    check(set(timings) == set(product(range(32), range(2), range(6), POLICIES)), "missing trial")
    check(any(x.startswith("E19 PASS forced") for x in lines) and
          any(x.startswith("E19 PASS 768 paths") for x in lines), "missing controls")
    return graphs, rows, timings


def summarize(rows, timings, name):
    print(name, "shuffle policy wall_median_us p95_of_case_medians gpu_median_us",
          "deadline hits/192 trials and /32 medians at", *DEADLINES)
    hits = {}
    for shuffle, policy in product(range(2), POLICIES):
        times = [[timings[i, shuffle, j, policy] for j in range(6)] for i in range(32)]
        wall = [median(w for w, _ in group) for group in times]
        gpu = [median(g for _, g in group) for group in times]
        hits[shuffle, policy] = {i for i, t in enumerate(wall) if t <= 2000}
        counts = [(sum(w <= d for group in times for w, _ in group), sum(t <= d for t in wall))
                  for d in DEADLINES]
        print(shuffle, policy, *(round(t, 2) for t in (median(wall), sorted(wall)[30], median(gpu))), *counts)
    for shuffle in range(2):
        for policy in ("symbolic", "neural"):
            for budget in ("16 nodes", "2 ms"):
                def success(p):
                    if budget == "2 ms":
                        return hits[shuffle, p]
                    return {i for i in range(32) if rows[i, shuffle, 16, p]["answer"]}
                a, b = success("hybrid"), success(policy)
                print(shuffle, budget, "hybrid vs", policy, "only A/B, both, neither",
                      len(a-b), len(b-a), len(a & b), 32-len(a | b))


def review(text):
    lines = text.splitlines()
    split = lines.index("$ build/pack/image/decode --image build/pack/image --hybrid-tests")
    check(lines[-1:] == ["Suite exit=0"] and "Clean working tree" in lines
          and "strict archive hit for search_route" in lines[split+1], "missing clean native run")
    first, second = parse(lines[:split]), parse(lines[split:])
    check(first[:2] == second[:2], "source/archive mismatch")
    rows = second[1]
    print("shuffle limit policy solved visits pops checks scores steps catchup")
    for shuffle, limit, policy in product(range(2), LIMITS, POLICIES):
        group = [rows[i, shuffle, limit, policy] for i in range(32)]
        totals = [sum(r[col] for r in group) for col in ("visits", "pops", "checks", "scores", "steps")]
        print(shuffle, limit, policy, sum(bool(r["answer"]) for r in group), *totals, totals[-1]-totals[-2])
    print("max relative L2", max(float(r["rel_L2"]) for r in rows.values()))
    print("maximum visits", max(r["visits"] for r in rows.values()))
    summarize(rows, first[2], "source")
    summarize(rows, second[2], "archive")


if __name__ == "__main__":
    review(Path(sys.argv[1]).read_text())
