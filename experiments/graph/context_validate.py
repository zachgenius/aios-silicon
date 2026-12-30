"""Independent validation after the E485 failure analysis. Never load the compiler with targets."""
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from random import Random
from statistics import mean, median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from assignment_router import reason
from context_cases import pairs
from context_factor import factor
from context_router import Context
from lexicon import Lexicon
from matching import Problem, require
from panel import packed
from panel_bench import CONTROL, external
from reason import encode, verify, worker
from reverse_table import compile_lexicon

FORMS = [("I prefer {} to {}.", 0), ("Avoid {}. Choose {}.", 1),
         ("{} is right. {} is wrong.", 0), ("Not {} but {}.", 1)]


def unseen(rep):
    groups = Path(__file__).with_name("context_more.txt").read_text().strip().split("\n\n")
    require(len(groups) == 8, "eight groups")
    for i, group in enumerate(groups):
        rows = [x.split("|") for x in group.splitlines()]
        rng = Random(487+i)
        rng.shuffle(rows)
        words = tuple(x for x,_ in rows)
        rng.shuffle(rows)
        labels = tuple(x for x,_ in rows)
        desc = tuple(x for _,x in rows)
        for j, (form, slot) in enumerate(FORMS):
            for k in (0, 1):
                a, b = desc, desc[1:]+desc[:1]
                if k:
                    a,b = b,a
                q = Problem(words[rep:]+words[:rep], tuple(form.format(x,y) for x,y in zip(a,b)))
                yield (i,j,k), q, labels if k == slot else labels[1:]+labels[:1]


def check(t):
    for data in (list(pairs("test")), list(unseen(0))):
        count = 0
        for key, q, _ in data:
            ids, _ = encode(t,q)
            if key[2]:
                require(all(Counter(x) == Counter(y) for x,y in zip(last, ids)), "tokens")
            last = ids
            s = factor(q.clues)
            if s:
                require(all(s.render(*p) == c for p,c in zip(zip(*s.columns), q.clues)), "lossy")
                count += 1
        print("lossless factors", count, "of", len(data))


def validate(t, tables, cmds, rep):
    scorers = {}
    modes = [(name, m) for m in ("direct", "reuse") for name in cmds]
    contexts = {name: Context(t, lambda x,y,n=name: packed(scorers[n], x, y)) for name in cmds}
    results = {key: [] for key in modes}
    cases = list(unseen(rep))
    for start in range(0, len(cases), 24):
        with ExitStack() as stack:
            for name in list(cmds)[::(-1 if rep else 1)]:
                scorers[name] = stack.enter_context(worker(cmds[name]))
                packed(scorers[name], [[42]*40]*4, [35,36,37,38])
            for key, q, target in cases[start:start+24]:
                offset = sum(key)%4
                order = modes[offset:] + modes[:offset]
                for name, mode in order[::(-1 if rep else 1)]:
                    tick = perf_counter()
                    ctx = contexts[name] if mode == "reuse" else None
                    result = reason(t, tables[name], q, scorer=lambda x,y: packed(scorers[name],x,y), context=ctx)
                    ms = (perf_counter()-tick)*1000
                    print(rep, key, name, mode, result.route, result.answer, target, round(ms, 4))
                    results[name,mode].append((key[1], result.answer == target, ms, result.status))
    for (name, mode), rows in results.items():
        require(len(rows)==64, "count")
        times = [x[2] for x in rows]
        print("summary", rep, name, mode, "exact", sum(x[1] for x in rows),
              "by20", sum(ok and ms <= 20 for _,ok,ms,_ in rows),
              "unresolved", sum(x[3] != "ok" for x in rows),
              "per_form", [sum(ok for f,ok,_,_ in rows if f == j) for j in range(4)],
              "median/mean", round(median(times), 4), round(mean(times), 4))
    for name, ctx in contexts.items():
        print(name, "probes/hits/uncertain", ctx.probes, ctx.hits, ctx.uncertain)


if __name__ == "__main__":
    root, pkg = (Path(x).resolve() for x in sys.argv[1:])
    t = verify(root)
    check(t)
    with TemporaryDirectory(dir="build/capture") as tmp:
        exe = external(Path(tmp).resolve())
        words = {w for _,q,_ in unseen(0) for w in q.words}
        require(len(words)==32 and words.isdisjoint(Lexicon(pkg/"answers.zip").words), "distinct labels")
        tables = {name:compile_lexicon(t, root, words, cmd) for name,cmd in
                  (("native",None), ("shared",[exe,"profile",CONTROL]))}
        for r in range(2):
            validate(t, tables, {"native":[pkg/"gpu/panel"], "shared":[exe,"shared",CONTROL]}, r)
