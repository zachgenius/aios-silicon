"""Offline E40 review. Rebuild word overlap, legal rankings and switched-clue controls."""
import hashlib
from itertools import permutations, product
import math
from pathlib import Path
import re
from statistics import mean
import struct
import sys

from qwen import check, SHA
from qwen_quant import trace, single

ROOT = Path(__file__).resolve().parents[1]
KIT_SHA = "1b496589f3a8366bc7a4c35fb49bfb7c5808c02a3a5b51b1e475232a79834548"
# Independently read leading-space IDs from the pinned tokenizer vocabulary.
TOKENS = ((19212, 22435, 21430, 45505), (30546, 1034, 23457, 5485),
          (6249, 23721, 2415, 4540), (15625, 5750, 47980, 21206))
NAMES = ("alphabetical", "lexical", "neural", "hybrid")


def fp32(x):
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def orders(left, right):
    words, scores = left[0]+right[0], left[1]+right[1]
    def key(pair, policy):
        a, b = pair
        lex = words[a]+words[b+4] if policy & 1 else 0
        score = fp32(scores[a]+scores[b+4]) if policy & 2 else 0
        return -lex, -score, a, b
    return [sorted(permutations(range(4), 2), key=lambda pair: key(pair, p)) for p in range(4)]


def overlap(clue, descriptions):
    terms = set(re.findall("[a-z]+", clue.lower()))
    return tuple(len(terms.intersection(text.split())) for text in descriptions)


def routed(lines):
    baseline = trace(ROOT/"results/2026-12-22-tool-pairs.txt")
    original = [s.split(",") for s in baseline if s.startswith("pair,")]
    actual = [s.split(",") for s in lines if s.startswith("route,")]
    check(len(actual) == len(original) == 48 and single(lines, "E40 routed") == "E40 routed PASS pairs=48",
          "missing routed results")
    calls = [0, 0, 0]
    work = [0, 0, 0]
    for base, row in zip(original, actual):
        check(len(row) == 15 and row[1:4] == base[1:4], "routed request identity")
        style = int(row[2])
        words = list(map(int, base[10:18]))
        values = {(i,j): words[i]+words[j+4] for i,j in permutations(range(4),2)}
        best = max(values.values())
        legal = [ij for ij,v in values.items() if v==best]
        mask = sum(1<<k for k in (0,1) if len({ij[k] for ij in legal}) > 1)
        steps = sum(int(base[k+4]) for k in (0,1) if (1<<k)&mask)
        check(int(row[4]) == mask and int(row[5]) == steps and row[6] == base[29][0],
              "wrong routing, work or top choice")
        for i in range(8):
            expected = base[18+i] if mask & (1<<(i//4)) else "0"
            check(row[7+i] == expected, "routed logit drift")
        calls[style] += mask.bit_count()
        work[style] += steps
    print("Hybrid top choices preserved", len(actual), "clues scored", calls, "forwards", work, sum(work))
    return calls, work


def review(path):
    lines = trace(path)
    check(SHA in single(lines, "E20 gpu="), "BF16 image mismatch")
    if any(l.startswith("E40 routed") for l in lines):
        return routed(lines)
    summary = single(lines, "E40 PASS ")
    check(summary.startswith("E40 PASS pairs=48 cpu=32 worst=") and
          0 <= float(summary.split("=")[-1]) < .001, "CPU parity")
    raw = (ROOT/"experiments/qwen/kits.tsv").read_bytes()
    check(hashlib.sha256(raw).hexdigest() == KIT_SHA, "kit drift")
    kits = [line.split("\t") for line in raw.decode().splitlines()]
    data = [line.split(",") for line in lines if line.startswith("pair,")]
    check(len(data) == 48, "incomplete panel")
    saved = {}
    panels = {k: [] for k in ("literal", "paraphrase", "mixed", "all", "switched")}
    work = [0, 0, 0]
    for row, (group, style, i) in zip(data, product(range(4), range(3), range(4))):
        check(len(row) == 30 and tuple(map(int, row[1:4])) == (group, style, i), "request order")
        lengths = tuple(map(int, row[4:6]))
        check(min(lengths) > 0 and sum(lengths) <= 126 and
              tuple(map(int, row[6:10])) == TOKENS[group], "prompt or token drift")
        work[style] += sum(lengths)
        kit = kits[4*group:4*group+4]
        tools, descriptions, *_ = zip(*sorted(kit))
        pair = (i, (i+1)%4)
        gold = tuple(tools.index(kit[k][0]) for k in pair)
        inputs = []
        for side, k in enumerate(pair):
            variant = int(style == 1 or (style == 2 and side == 1))
            words = overlap(kit[k][2+variant], descriptions)
            start = side*4
            check(tuple(map(int, row[10+start:14+start])) == words, "word counts")
            scores = tuple(map(fp32, row[18+start:22+start]))
            check(all(map(math.isfinite, scores)), "nonfinite scores")
            value = (words, scores, lengths[side])
            check(saved.setdefault((group, variant, k), value) == value, "role or request leakage")
            inputs.append(value)
        rankings = orders(*inputs)
        for p, ranking in enumerate(rankings):
            encoded = "".join(format(4*a+b, "x") for a, b in ranking)
            check(row[26+p] == encoded, f"GPU ranking mismatch {group}/{style}/{i}/{p}")
        panels[("literal","paraphrase","mixed")[style]].append((gold, rankings))
    check(len(saved) == 32, "missing role")
    for group in range(4):
        kit = kits[4*group:4*group+4]
        names = sorted(row[0] for row in kit)
        for i,j in permutations(range(4), 2):
            gold = (names.index(kit[i][0]), names.index(kit[j][0]))
            a,b = saved[group,1,i], saved[group,1,j]
            panels["all"].append((gold, orders(a,b)))
            panels["switched"].append((gold, orders(b,a)))
    print("Forwards by style", work, "total", sum(work))
    for name, rows in panels.items():
        for p, policy in enumerate(NAMES):
            ranks = [ranking[p].index(gold)+1 for gold, ranking in rows]
            print(name, policy, len(rows), "first", ranks.count(1), "top3", sum(k<=3 for k in ranks),
                  "mean", round(mean(ranks), 3), "misses", [i for i,k in enumerate(ranks) if k>1])
    return panels


if __name__ == "__main__":
    review(sys.argv[1])
