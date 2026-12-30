"""Phase 4 frozen deployment control. Warm per-problem timing starts before tokenization."""
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import struct
import subprocess
import sys
import tempfile
from time import perf_counter

from tokenizers import Tokenizer

from matching import N, cases, evaluate, legal, require, solve

VOCAB = 151936
PIN = "06d4bb8424faed4ab8e281f97b425c4bb1985c25f67ad76ae4fec738927934bf"


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify(root):
    report = root / "acceptance.json"
    require(digest(report) == PIN, "expected E458 deployment")
    meta = json.loads(report.read_text())
    for name, sha in meta["files"].items():
        require(digest(root / name) == sha, name)
    require(digest(root / "tokenizer.json") == meta["source"]["tokenizer.json"], "tokenizer")
    print("deployment", PIN, "source", meta["source"]["model.safetensors"])
    return Tokenizer.from_file(str(root / "tokenizer.json"))


@contextmanager
def worker(cmd):
    with tempfile.TemporaryFile() as log, subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log) as p:
        try:
            yield p
            p.stdin.close()
            require(p.wait(timeout=30) == 0 and not p.stdout.read(), "worker exit")
        finally:
            if p.poll() is None:
                p.kill()
                p.wait()
            log.seek(0)
            lines = log.read().decode(errors="replace").splitlines()
            for line in lines:
                if line.startswith("GPU ") or "offloaded " in line:
                    print(line)
            if p.returncode:
                print("\n".join(lines[-8:]))


def encode(t, problem):
    prompts = [t.encode(x, add_special_tokens=False).ids for x in problem.prompts()]
    options = [t.encode(" " + w, add_special_tokens=False).ids for w in problem.words]
    require(all(len(x) == 1 for x in options), "single-token options")
    require(all(32 <= len(x) <= 64 for x in prompts), "prompt length")
    return prompts, [x[0] for x in options]


def serial(p, prompts, options):
    rows = []
    for ids in prompts:
        p.stdin.write(struct.pack(f"<II{len(ids)}I", len(ids), 1, *ids))
        p.stdin.flush()
        raw = p.stdout.read(VOCAB * 4)
        require(len(raw) == VOCAB * 4, "short scores")
        rows.append([struct.unpack_from("<f", raw, j * 4)[0] for j in options])
    return rows


def trial(t, problem, score, prepare=encode):
    start = perf_counter()
    prompts, options = prepare(t, problem)
    middle = perf_counter()
    rows = score(prompts, options)
    end = perf_counter()
    path = solve(rows, "exact")
    require(legal(path), "illegal assignment")
    return rows, path, (perf_counter() - start) * 1000, (end - middle) * 1000


def pilot(root):
    t = verify(root)
    policies = ("local", "greedy", "exact")
    totals = {k: [] for k in policies}
    times, scores = [], []
    with worker([root / "window", "scores"]) as p:
        def score(x, y):
            return serial(p, x, y)

        trial(t, next(cases("pilot"))[1], score)
        for i, problem, truth in cases("pilot"):
            rows, path, ms, neural = trial(t, problem, score)
            times.append(ms)
            scores.append(neural)
            print(i, problem.words, "truth", truth, "ms", round(ms, 3), "scoring", round(neural, 3))
            for policy in policies:
                result = solve(rows, policy)
                totals[policy].append(evaluate(result, truth))
                print(policy, result, "legal/exact/items", *totals[policy][-1])
    for policy in policies:
        print(policy, "legal/exact/items", *map(sum, zip(*totals[policy])))
    print("median_ms", median(times), "scoring_ms", median(scores), "calls/problem", N)


if __name__ == "__main__":
    pilot(Path(sys.argv[1]).resolve())
