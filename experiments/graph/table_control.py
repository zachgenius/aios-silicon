"""Transfer the same label compiler to the external BF16 reference."""
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory

from matching import cases, evaluate
from panel_bench import CONTROL, external
from panel_held import stress
from reason import verify
from reverse_table import compile_lexicon, timed


def compare(t, root, other, split, repeat):
    groups = list(cases(split, repeat))
    words = {w for _, q, _ in groups for w in q.words}
    engines = {"native": None, "external": [other, "profile", CONTROL]}
    print("split", split, "repeat", repeat)
    tables = {}
    for name in list(engines)[::(-1 if repeat else 1)]:
        print("building", name)
        tables[name] = compile_lexicon(t, root, words, engines[name])
    for variant in ("plain", "exclude"):
        totals = {name: [] for name in tables}
        agreement = 0
        for i, q, truth in groups:
            if variant == "exclude":
                q = stress(i, q, truth)
            paths = []
            for name, table in tables.items():
                answer, ms = timed(t, q, "reverse", table, {})
                totals[name].append((*evaluate(answer, truth), ms))
                paths.append(answer)
                print(i, variant, name, "truth", truth, "answer", answer, "ms %.5f" % ms)
            agreement += paths[0] == paths[1]
        print("agreement", variant, agreement)
        for name, rows in totals.items():
            valid, exact, hits, times = zip(*rows)
            print(split, repeat, variant, name, "legal/exact/items", sum(valid), sum(exact),
                  sum(hits), "median %.5f max %.5f" % (median(times), max(times)))


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    tokenizer = verify(root)
    with TemporaryDirectory(dir="build/capture") as tmp:
        other = external(Path(tmp).resolve())
        for repeat in range(2):
            for split in ("held", "fresh"):
                compare(tokenizer, root, other, split, repeat)
