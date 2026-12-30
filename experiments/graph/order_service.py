"""Bounded JSONL assignment service. Default to CPU evidence and explicit abstentions."""
import argparse
from contextlib import ExitStack, redirect_stdout
from dataclasses import asdict
import json
from pathlib import Path
import sys
from time import perf_counter

from assignment_router import reason
from context_router import Context
from lexicon import Lexicon
from matching import Problem, require
from panel import packed
from reason import digest, worker


class Session:
    def __init__(self, root, policy, profiles=None):
        self.root = root
        self.policy = policy
        self.manifest = json.loads((root / "files.json").read_text())
        self.check("answers.zip")
        self.lex = Lexicon(root / "answers.zip")
        self.stack = ExitStack()
        self.jobs = self.starts = 0
        self.context = None
        if policy in ("context", "prepared"):
            self.context = Context(self.lex.tokenizer, self.score if policy == "context" else None)
        if profiles is not None:
            require(self.context is not None, "profiles require context or prepared policy")
            saved = json.loads(profiles.read_text())
            require(saved["binding"] == self.binding(), "incompatible profile")
            rows = saved["entries"]
            require(isinstance(rows, dict) and len(rows) <= self.context.limit, "profile size")
            for key, value in rows.items():
                require(len(key) == 64 and bytes.fromhex(key).hex() == key and
                        type(value) is int and value in (0, 1), "invalid profile entry")
                self.context.entries[bytes.fromhex(key)] = value

    def binding(self):
        return {key: self.manifest[key] for key in
                ("answers.zip", "gpu/panel", "context_router.py", "context_factor.py")}

    def check(self, name):
        require(digest(self.root / name) == self.manifest[name], "changed file " + name)

    def close(self):
        with redirect_stdout(sys.stderr):
            self.stack.close()

    def score(self, prompts, keys):
        if self.jobs % 64 == 0:
            self.close()
            if not self.starts:
                for name in self.manifest:
                    if name.startswith("gpu/"):
                        self.check(name)
            self.gpu = self.stack.enter_context(worker([self.root / "gpu/panel"]))
            self.starts += 1
        self.jobs += 1
        return packed(self.gpu, prompts, keys)

    def request(self, data):
        problem = Problem(tuple(data["words"]), tuple(data["clues"]))
        policy = "route" if self.context is not None else self.policy
        return reason(self.lex.tokenizer, self.lex.rows, problem, data.get("steps", ()),
                      policy, None if self.policy == "prepared" else self.score, context=self.context)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--policy", choices=("table", "route", "full", "symbolic", "context", "prepared"),
                     default="table")
    cli.add_argument("--profiles", type=Path)
    args = cli.parse_args()
    session = Session(Path(__file__).resolve().parent, args.policy, args.profiles)
    try:
        for line in sys.stdin:
            start = perf_counter()
            try:
                data = json.loads(line) if len(line) <= 16384 else None
                if (isinstance(data, dict) and set(data) in ({"words", "clues"}, {"words", "clues", "steps"})
                        and isinstance(data["words"], list) and isinstance(data["clues"], list)):
                    result = asdict(session.request(data))
                else:
                    result = {"status": "invalid"}
            except (json.JSONDecodeError, RecursionError):
                result = {"status": "invalid"}
            result.update(ms=(perf_counter()-start)*1000, starts=session.starts)
            print(json.dumps(result, separators=(",", ":")), flush=True)
    finally:
        session.close()


if __name__ == "__main__":
    main()
