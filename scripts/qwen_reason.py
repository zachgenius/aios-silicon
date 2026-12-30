"""Offline verification of bounded Qwen answer and DFS records. No model needed."""
from collections import Counter
from itertools import product
from pathlib import Path
import hashlib
import math
import re
import sys

from qwen import check, SHA
from qwen_quant import trace, single

ROOT = Path(__file__).resolve().parents[1]
EOS = (151643, 151645)
MIX = "e6d7009ab590fd4903fe63cb92373364f2dc1001c6a23cc1f87f77c148962f42"


def tasks(name="subsets"):
    data = (ROOT / "experiments/qwen" / (name + ".txt")).read_bytes()
    digest = {"subsets": "3641816dfcb3843c5894d2a9b473e4b35e5d532dd669e6dfe5267e74e0636126",
              "reserve": "d9adf1c7b617708aab7df55cbced2c6e7afbcc538d8082cf2f1bdb5b82777c96"}
    check(hashlib.sha256(data).hexdigest() == digest[name],
          "task fingerprint")
    out = []
    for line in data.splitlines():
        *a, target = map(int, line.split())
        check(len(a) == 5 and len(set(a)) == 5, "five distinct operands")
        for values in (a, a[::-1]):
            solutions = [bits for bits in product((0, 1), repeat=5)
                         if sum(x*b for x, b in zip(values, bits)) == target]
            check(len(solutions) == 1, "ambiguous task")
            out.append((values, target, solutions[0]))
    return out


def classify(data, stop, key):
    if stop == "length":
        return "truncated"
    field = data.strip()
    if not re.fullmatch(rb"[01]{5}", field):
        return "malformed"
    return "correct" if tuple(b-48 for b in field) == key else "incorrect"


def pairs(solved):
    return sum(i in solved and i+1 in solved for i in range(0, 24, 2))


def free(lines, cases, cap=24):
    # The saved text and IDs were cross-checked against the pinned tokenizer.
    fingerprints = {24: "6342b1a2024a404a5e20e02f07b7523e6de72b502078a709166b1601c1f8dd0e",
                    64: "1353f4a27431708ba18421d1dba000c00cc50766081b8b4829258746e3316f9c"}
    check(hashlib.sha256("\n".join(lines).encode()).hexdigest() == fingerprints[cap],
          "free response or token drift")
    outcomes = Counter()
    solved = set()
    total = 0
    check(len(lines) == len(cases), "incomplete free answers")
    for i, (line, (_, _, key)) in enumerate(zip(lines, cases)):
        tag, num, prefix, steps, submits, waits, stop, data, *tokens = line.split(",")
        ids = list(map(int, tokens))
        check((tag, num, submits, waits) == ("free", str(i), "1", "1"), "answer identity")
        check(1 <= int(prefix) <= 128-cap and 1 <= len(ids) <= cap and
              int(steps) == int(prefix)+len(ids)-1, "work count")
        check(all(0 <= v < 151669 for v in ids) and not set(ids[:-1]).intersection(EOS) and
              ((stop == "eos" and ids[-1] in EOS) or
               (stop == "length" and len(ids) == cap and ids[-1] not in EOS)), "stop")
        result = classify(bytes.fromhex(data), stop, key)
        outcomes[result] += 1
        if result == "correct":
            solved.add(i)
        total += int(steps)
    print("free", dict(outcomes), "pairs", pairs(solved), "forwards", total)


def tree(line, index, task, levels, cap):
    a, target, key = task
    tag, *cols = line.split(",")
    i, prefix, model, limit, stop, n, calls, steps, leaves, restores, last = map(int, cols[:11])
    visits = cols[11:]
    check((tag, i, model, limit) == ("tree", index, levels, cap) and 1 <= prefix <= 123, "tree identity")
    check(1 <= n == len(visits) <= cap, "tree size")
    events = []
    # Recursion and full tuples independently check the device's heap indices,
    # first-child stack, cursor restores, verification and work accounting.
    def walk(bits, node):
        depth = len(bits)
        if depth == 5:
            return sum(x*b for x, b in zip(a, bits)) == target
        scored = depth < levels
        if scored:
            check(len(events) < n, "missing child")
            parts = visits[len(events)].split(":")
            check(len(parts) == 3, "missing score")
            z, o = map(float, parts[1:])
            check(math.isfinite(z) and math.isfinite(o), "invalid logits")
            first = int(o > z)
        else:
            def priority(bit):
                used = sum(x*b for x, b in zip(a, bits+(bit,)))
                return abs(target-used-sum(a[depth+1:])/2)
            first = min((0, 1), key=priority)
        for bit in (first, 1-first):
            child = node*2+bit
            check(len(events) < n, "missing child")
            parts = visits[len(events)].split(":")
            active = scored and bit == first
            check(int(parts[0]) == child and len(parts) == (3 if active else 1), "path mismatch")
            events.append((child, int(active)))
            if depth == 4 and bits+(bit,) == key:
                return True
            if len(events) == cap:
                return False
            if walk(bits+(bit,), child):
                return True
            if len(events) == cap:
                return False
        return False
    solved = walk((), 1)
    count = sum(x >= 32 for x, _ in events)
    check(n == len(events) and calls == sum(s for _, s in events) and
          steps == (prefix-1+calls if calls else 0) and leaves == count, "incorrect accounting")
    check(stop == (1 if solved else 3 if count == 32 else 2) and
          restores == count-int(solved or count == 32), "bad stop or rollback")
    if stop == 3:
        check(last == 1, "did not unwind")
    if solved:
        check(last == events[-1][0] and tuple(map(int, bin(last)[3:])) == key, "wrong answer")
    return prefix, events, solved


def compare(rows, cases, policies, mixed=False, narrow=False):
    check(len(rows) == len(policies)*len(cases), "missing searches")
    panels = {level: [] for level in policies}
    for i, case in enumerate(cases):
        prefixes = set()
        shared = {}
        for j, level in enumerate(policies):
            row = rows[i*len(policies)+j]
            result = tree(row, i, case, level, 16)
            prefixes.add(result[0])
            panels[level].append(result)
            # Shared scored prefixes must carry exactly the same two logits.
            for v in row.split(",")[12:]:
                bits = v.split(":")
                if len(bits) == 3:
                    node = int(bits[0])//2
                    check(shared.setdefault(node, bits[1:]) == bits[1:], "policy score drift")
        check(len(prefixes) == 1, "prompt mismatch")
    for level, panel in panels.items():
        print("initial two bits", dict(Counter((e[1][0] & 3) for _, e, _ in panel)))
        for cap in (5, 9, 16):
            solved = set()
            visits = steps = leaves = heads = 0
            for i, (p, events, ok) in enumerate(panel):
                cut = events[:cap]
                if ok and len(events) <= cap:
                    solved.add(i)
                calls = sum(v for _, v in cut)
                steps += p-1+calls if calls else 0
                heads += calls
                visits += len(cut)
                leaves += sum(node >= 32 for node, _ in cut)
            head = 151936*(640 if mixed else 2048)
            trunk = (460701696 if mixed else 1192099840) - 131072 - head
            matrix = trunk*steps + (head//151936*2 if narrow else head)*heads
            print(f"levels={level} cap={cap} solved={len(solved)} pairs={pairs(solved)} "
                  f"nodes={visits} leaves={leaves} steps={steps} heads={heads} matrix={matrix} ids={sorted(solved)}")
    return panels


def simulate(task, cap, flags):
    a, target, key = task
    path = []
    leaves = pruned = answer = 0

    def dfs(bits, allowance):
        nonlocal leaves, pruned, answer
        start = len(path)
        depth = len(bits)
        h = 5-depth
        if bits:
            path.append(int("1"+"".join(map(str, bits)), 2))
            allowance -= 1
            if not h:
                leaves += 1
                if bits == key:
                    answer = path[-1]
                return
        need = target-sum(x*b for x, b in zip(a, bits))
        if bits and flags & 2 and not 0 <= need <= sum(a[depth:]):
            pruned += 1
            return
        def priority(bit):
            return abs(need-bit*a[depth]-sum(a[depth+1:])/2)
        first, second = sorted((0, 1), key=priority)
        split = flags & 1 and 2*h <= allowance < sum(2**k for k in range(1, h+1))
        dfs(bits+(first,), allowance-h if split else allowance)
        remaining = allowance - (len(path)-start-int(bool(bits)))
        if not answer and remaining >= h:
            dfs(bits+(second,), remaining)

    dfs((), cap)
    return [len(path), leaves, pruned, answer, *path]


def budget(lines):
    check(single(lines, "budget,").endswith(",24"), "budget header")
    cases = tasks("reserve")
    rows = [r for r in lines if r.startswith("job,")]
    totals = {}
    check(len(rows) == 384, "incomplete budget panel")
    it = iter(rows)
    for i, task in enumerate(cases):
        for cap in (5, 9, 16, 62):
            for flags in range(4):
                row = list(map(int, next(it).split(",")[1:]))
                expected = simulate(task, cap, flags)
                check(row == [i, cap, flags, *expected], f"budget replay {i}/{cap}/{flags}")
                n, leaves, pruned, answer = expected[:4]
                check(n <= cap and (answer or cap != 62), "budget invariant")
                data, solved = totals.setdefault((cap, flags), (Counter(), set()))
                data.update(nodes=n, leaves=leaves, cuts=pruned)
                if answer:
                    solved.add(i)
    for (cap, flags), (data, solved) in totals.items():
        print("cap", cap, "flags", flags, "solved", len(solved), "pairs", pairs(solved),
              dict(data), "ids", sorted(solved))
    return totals


def review(path):
    lines = trace(path)
    if "$ make qwen-reason-cli" in lines:
        check(single(lines, "CLI PASS") == "CLI PASS valid=6 invalid=8", "CLI tests")
        requests = [l for l in lines if l.startswith("./build/qwen-reason")]
        check(len(requests) == 6 and sum("verified=1" in l for l in requests) == 4, "CLI requests")
        return
    check(single(lines, "reason PASS") == "reason PASS", "incomplete study")
    if any(l.startswith("budget,") for l in lines):
        return budget(lines)
    _, stage, size, digest = single(lines, "study,").split(",")
    mixed = stage.startswith("mixed-")
    expected = (460701696, MIX) if mixed else (1192099840, SHA)
    check((int(size), digest) == expected, "wrong image")
    rows = [l for l in lines if l.startswith(("free,", "tree,", "audit,"))]
    print(stage, single(lines, "Source "))
    cases = tasks()
    if stage in ("smoke", "mixed-smoke"):
        _, answer, visits, steps, stops = single(lines, "smoke,").split(",")
        check(answer == "35" and 5 <= int(visits) <= 62 and 62 <= int(steps) <= 88 and
              stops == "2", "ordinary generation or search drift")
    elif stage == "free":
        free(rows, cases)
    elif stage == "long":
        free(rows, cases[:4], 64)
        original = trace(ROOT/"results/2026-12-22-qwen-reason-free.txt")
        base = [l for l in original if l.startswith("free,")]
        for short, long in zip(base, rows):
            check(short.split(",")[8:] == long.split(",")[8:32], "original prefix changed")
    elif stage in ("panel", "mixed-panel", "bits", "mixed-bits"):
        narrow = stage.endswith("bits")
        if narrow:
            control = stage.replace("bits", "panel")
            original = trace(ROOT/f"results/2026-12-22-qwen-reason-{control}.txt")
            check(rows == [l for l in original if l.startswith("tree,")], "binary head drift")
            print("All paths and round-trip FP32 score strings agree")
        return compare(rows, cases, [0, 5, 2], mixed, narrow)
    elif stage in ("audit", "mixed-audit"):
        check(len(rows) == 2, "audit records")
        tree(rows[0], 0, ([1, 2, 3, 4, 5], 16, None), 5, 62)
        fields = rows[1].split(",")
        check(fields[:-1] == ["audit", "31", "62", "6"] and 0 <= float(fields[-1]) < .001,
              "audit bounds")
        print("CPU replay", fields[-1])
    else:
        raise ValueError("unknown stage")


if __name__ == "__main__":
    for path in sys.argv[1:]:
        review(path)
