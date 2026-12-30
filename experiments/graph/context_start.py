"""Phase 5 baseline on Phase 4 contextual requests."""
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

from assignment_router import reason
from context_cases import audit, pairs
from lexicon import Lexicon
from matching import require
from panel import packed
from reason import digest, worker
import json


def main(pkg):
    for f, sha in json.loads((pkg/"files.json").read_text()).items():
        require(digest(pkg/f) == sha, f)
    lex = Lexicon(pkg/"answers.zip")
    for split in ("pilot", "test"):
        audit(lex.tokenizer, split)
    times, exact = [], []
    with worker([pkg/"gpu/panel"]) as p:
        for key, q, target in pairs("pilot"):
            start = perf_counter()
            ans = reason(lex.tokenizer, lex.rows, q, scorer=lambda x,y: packed(p,x,y))
            ms = (perf_counter()-start)*1000
            require(ans.route == "decoder", "contextual path")
            print(key, ans.answer, target, "%.3f" % ms)
            times.append(ms)
            exact.append(ans.answer == target)
    print("native Phase 4 pilot", sum(exact), "of", len(exact), "first", times[0],
          "warm median", median(times[1:]), "by20", sum(x and m <= 20 for x,m in zip(exact,times)))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
