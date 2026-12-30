"""Reconstruct E18 search stacks and compare complete source and archive traces."""
import csv
from itertools import product
from math import isfinite
from pathlib import Path
from statistics import median
import sys

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_"
POLICIES = ("fixed", "symbolic", "model")
CAPS = (8, 16, 32)
SENTENCES = (
    (403, 407, 261, 378, 317, 286, 399, 393),
    (385, 328, 326, 394, 261, 370, 393, 374),
    (317, 269, 326, 337, 335, 261, 376, 374),
    (338, 286, 399, 393, 267, 337, 335, 405),
)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def replay(graph, row):
    finish, edges, ids = graph
    path, pending = [], [set(range(8))]
    checks = pops = 0
    expanded = set()
    history = row["history"]
    check(1 <= len(history) == row["visits"] <= row["cap"], "bad visit count")
    solved = False
    for char in history:
        depth, v = divmod(ALPHABET.index(char), 8)
        check(not solved and len(path) == depth and v in pending[-1], "illegal DFS edge")
        if row["policy"] == "fixed":
            check(v == min(pending[-1]), "wrong fixed order")
        elif row["policy"] == "symbolic":
            def rank(candidate):
                return len(edges[candidate].difference(path)) or 9, candidate
            check(v == min(pending[-1], key=rank), "wrong degree order")
        else:
            expanded.add(tuple(path))
        pending[-1].remove(v)
        path.append(v)
        pending.append(edges[v].difference(path))
        if len(path) == 8:
            checks += 1
            solved = v == finish
        while not solved and path and not pending[-1]:
            pops += 1
            pending.pop()
            path.pop()
    expected = "solved" if solved else "budget" if pending[-1] else "exhausted"
    check(expected == row["status"], "incorrect stop reason")
    check(expected != "budget" or len(history) == row["cap"], "stopped early")
    check((pops, checks, len(expanded)) == (row["pops"], row["checks"], row["calls"]),
          "incorrect rollback, terminal or forward counts")
    if solved:
        return tuple(ids[v] for v in path)


def parse(lines):
    graphs, rows = {}, {}
    for line in lines:
        if not line.startswith("graph,"):
            continue
        fields = list(map(int, line.split(",")[1:]))
        case, shuffle, finish = fields[:3]
        check(len(fields) == 19 and (case, shuffle) not in graphs, "invalid graph record")
        masks, ids = fields[3:11], fields[11:]
        check(finish in range(8) and sorted(ids) == sorted(SENTENCES[case % 4]), "bad graph")
        edges = []
        for v, mask in enumerate(masks):
            adj = {j for j in range(8) if mask & (1 << j)}
            check(0 < mask < 256 and len(adj) == 3 and v not in adj, "bad successors")
            edges.append(adj)
        graphs[case, shuffle] = (finish, edges, ids)
    check(set(graphs) == set(product(range(32), range(2))), "missing graph")
    for case in range(32):
        finish, edges, ids = graphs[case, 0]
        ring = [ids.index(word) for word in SENTENCES[case % 4]]
        check(ring[-1] == finish and all(ring[i] in edges[ring[i-1]] for i in range(8)),
              "missing planted solution")
        check(graphs[case, 1][:2] == (finish, edges), "relabeling changed topology")
    for row in csv.DictReader(line for line in lines if line.startswith("route,")):
        for col in "case shuffle cap visits checks pops calls".split():
            row[col] = int(row[col])
        key = row["case"], row["shuffle"], row["cap"], row["policy"]
        check(key not in rows and 0 <= float(row["rel_L2"]) < 1e-4, "duplicate or replay error")
        us = [float(row.pop(f"us{i}")) for i in range(3)]
        check(all(isfinite(t) and (t > 0 if key[2] == 16 else t == 0) for t in us),
              "unexpected timing sample")
        row["answer"] = replay(graphs[key[:2]], row)
        rows[key] = row, median(us)
    check(set(rows) == set(product(range(32), range(2), CAPS, POLICIES)), "missing traversal")
    for (case, shuffle, cap, policy), (row, _) in rows.items():
        full = rows[case, shuffle, 32, policy][0]
        check(row["history"] == full["history"][:cap], "larger cap changed earlier decisions")
        if policy != "model":
            check(row["history"] == rows[case, 0, cap, policy][0]["history"], "label leak")
    return graphs, rows


def review(text):
    lines = text.splitlines()
    split = lines.index("$ build/pack/image/decode --image build/pack/image --search-tests")
    check("Clean working tree" in lines and lines[-1:] == ["Suite exit=0"]
          and "strict archive hit for search_route" in lines[split+1], "missing clean native run")
    sections = (lines[:split], lines[split:])
    for section in sections:
        check(sum(line.startswith("E18 PASS") for line in section) == 2, "missing checks")
    (g1, source), (g2, image) = map(parse, sections)
    check(g1 == g2 and all(source[k][0] == image[k][0] for k in source),
          "source/archive records disagree")
    print("shuffle cap policy solved visits full_checks rejected pops forwards recovered median_gpu_us")
    for shuffle, cap, policy in product(range(2), CAPS, POLICIES):
        samples = [image[i, shuffle, cap, policy] for i in range(32)]
        data = [row for row, _ in samples]
        solved = [r for r in data if r["status"] == "solved"]
        visits, checks, pops, calls = (sum(r[col] for r in data)
                                      for col in ("visits", "checks", "pops", "calls"))
        print(shuffle, cap, policy, len(solved), visits, checks, checks-len(solved), pops, calls,
              sum(r["checks"] > 1 for r in solved),
              round(median(t for _, t in samples), 2) if cap == 16 else "-")
    for shuffle in range(2):
        wins = [{i for i in range(32) if image[i, shuffle, 16, p][0]["status"] == "solved"}
                for p in ("model", "symbolic")]
        print("shuffle", shuffle, "cap 16 model-only / symbolic-only / both / neither",
              len(wins[0]-wins[1]), len(wins[1]-wins[0]), len(wins[0]&wins[1]), 32-len(set.union(*wins)))
    for policy in POLICIES:
        exact = sum(image[i, 0, 16, policy][0]["answer"] == SENTENCES[i % 4] for i in range(32))
        print("cap 16 aligned exact planted route", policy, exact)
    print("worst relative L2", max(float(r["rel_L2"]) for r, _ in image.values()))


if __name__ == "__main__":
    review(Path(sys.argv[1]).read_text())
