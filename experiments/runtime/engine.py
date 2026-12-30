"""Local JSONL server. Run in an exported runtime directory."""
from contextlib import ExitStack, redirect_stdout
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parent


def verify():
    index = json.loads((ROOT / "index.json").read_text())
    for name, sha in index["files"].items():
        with (ROOT / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                raise ValueError("changed artifact " + name)


if __name__ == "__main__":
    verify()

from comparison import apply, check, extreme, field, infer
from generation import brief, generate, prompt_ids, result
from order_service import Session
from reason import worker
from synthesis import explicit, learn


class Engine:
    def __init__(self):
        self.session = Session(ROOT, "context")
        self.t = self.session.lex.tokenizer
        self.rules = {}
        self.stack = ExitStack()
        self.calls = self.starts = 0

    def close(self):
        with redirect_stdout(sys.stderr):
            self.stack.close()
            self.session.close()

    def request(self, d):
        check(type(d) is dict, "object")
        task = d["task"]
        keys = set(d) - {"task"}
        if task == "assign":
            check(keys in ({"words","clues"}, {"words","clues","steps"}), "assignment")
            check(all(type(d[k]) is list and len(d[k]) == 4 and
                      all(isinstance(v,str) for v in d[k]) for k in ("words","clues")), "fields")
            check(type(d.get("steps", [])) is list, "steps")
            return asdict(self.session.request(d))
        if task == "compare":
            if keys == {"op","items"}:
                return dict(extreme(d["op"], d["items"]), intent="declared")
            check(keys == {"question","unit","items"}, "comparison")
            extreme("min", d["items"])  # Validate even when the model abstains.
            key = field(d["question"]), field(d["unit"], 40)
            hit = key in self.rules
            if not hit:
                rule = infer(self.t, self.session.score, *key)
                if len(self.rules) == 64:
                    self.rules.pop(next(iter(self.rules)))
                self.rules[key] = rule
            rule = self.rules[key]
            return dict(apply(rule, d["items"]), cache_hit=hit, margins=rule["margins"])
        if task in ("learn", "run"):
            check(keys == {"inputs", "examples" if task == "learn" else "expression"}, "program")
            rows = d["inputs"]
            check(type(rows) is list and 1 <= len(rows) <= 256, "batch")
            p = learn(d["examples"]) if task == "learn" else explicit(d["expression"], rows[0])
            return dict(status="compiled" if p.trees else "no_match", tested=p.tested,
                        hypotheses=len(p.trees), programs=p.trees, answers=[p.execute(x) for x in rows])
        if task == "generate":
            check("prompt" in keys and keys <= {"prompt", "mode", "tokens"}, "generation")
            mode, count = d.get("mode", "raw"), d.get("tokens", 12)
            check(mode in ("raw", "chat", "short"), "mode")
            prompt = d["prompt"]
            check(isinstance(prompt,str) and prompt.strip(), "prompt")
            if mode == "short":
                prompt = brief(prompt)
            ids = prompt_ids(self.t, prompt, mode != "raw", count, mode == "short")
            if self.calls % 64 == 0:
                with redirect_stdout(sys.stderr):
                    self.stack.close()
                self.proc = self.stack.enter_context(worker([ROOT / "text/window", "single"]))
                self.starts += 1
            self.calls += 1
            return result(self.t, generate(self.proc, ids, count))
        raise ValueError("unknown task")


def unique(pairs):
    d = dict(pairs)
    check(len(d) == len(pairs), "duplicate keys")
    return d


def main():
    engine = Engine()
    try:
        stream = sys.stdin.buffer
        while line := stream.readline(65537):
            start = perf_counter()
            try:
                if len(line) > 65536:
                    while line and not line.endswith(b"\n"):
                        line = stream.readline(65537)
                    raise ValueError("line limit")
                data = json.loads(line.decode("utf-8"), object_pairs_hook=unique)
                reply = engine.request(data)
            except (ValueError, KeyError, IndexError, TypeError, RecursionError, AttributeError):
                reply = dict(status="invalid")
            reply.update(ms=1000*(perf_counter()-start), text_starts=engine.starts,
                         panel_starts=engine.session.starts)
            print(json.dumps(reply, allow_nan=False, separators=(",",":")), flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
