"""Compile at most 32 recurring forms from unlabeled request examples."""
import json
from pathlib import Path
import sys

from matching import Problem, require
from order_service import Session
from program import compile_plan


def main():
    require(len(sys.argv) == 2, "context_prepare.py OUTPUT < examples.jsonl")
    session = Session(Path(__file__).resolve().parent, "context")
    try:
        ctx = session.context
        count = 0
        for line in sys.stdin:
            count += 1
            require(count <= 32 and len(line) <= 16384, "at most 32 examples")
            data = json.loads(line)
            require(set(data) == {"words", "clues"} and isinstance(data["words"], list)
                    and isinstance(data["clues"], list), "unlabeled examples only")
            q = Problem(tuple(data["words"]), tuple(data["clues"]))
            plan = compile_plan(q, ())
            require(plan.contextual and set(q.words) <= session.lex.words, "expected in-vocabulary contrast")
            if ctx(plan.clean) is None:
                print("skipped example", count, file=sys.stderr)
        entries = {key.hex(): value for key, value in ctx.entries.items() if value is not None}
        require(entries, "no confident profiles")
        with Path(sys.argv[1]).open("x") as f:
            json.dump({"binding": session.binding(), "entries": entries}, f, sort_keys=True)
        print("examples", count, "probes", ctx.probes, "saved", len(entries))
    finally:
        session.close()


if __name__ == "__main__":
    main()
