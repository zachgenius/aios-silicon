"""Test candidate/clue affinity without running the decoder. No learned calibration."""
import json
from math import sqrt
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

from matching import cases, require
from lexicon import prepare
from panel import packed
from panel_bench import summarize
from reason import digest, trial, verify, worker

SOURCE = Path("models/qwen3/model.safetensors")
WEIGHTS = {"input": (1, 0), "output": (0, 1), "both": (0.5, 0.5)}


def compile_tables(root, tmp):
    report = json.loads((root / "acceptance.json").read_text())
    require(digest(SOURCE) == report["source"][SOURCE.name], "checkpoint")
    with SOURCE.open("rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(size))
    offsets = []
    shape = header["model.embed_tokens.weight"]["shape"]
    vocab, dim = shape
    for name in ("model.embed_tokens.weight", "lm_head.weight"):
        layer = header[name]
        start, end = layer["data_offsets"]
        require(layer["dtype"] == "BF16" and layer["shape"] == shape and
                end - start == vocab * dim * 2, name)
        offsets.append(8 + size + start)
    exe = tmp / "affinity"
    subprocess.run(["xcrun", "clang++", "-std=c++20", "-O3", "-ffp-contract=off",
                    Path(__file__).with_name("affinity.cpp"), "-o", exe], check=True)
    print("table worker", digest(exe), "shape", shape, "offsets", offsets)

    def command(key, maximum=False):
        a, b = WEIGHTS[key]
        return [exe, SOURCE, str(dim), str(vocab), str(offsets[0]), str(a),
                str(offsets[1]), str(b), str(int(maximum))]

    return command


def check_math(command):
    args = command("both")
    scores = []
    with SOURCE.open("rb") as f:
        for offset in (args[4], args[6]):
            dim = int(args[2])
            f.seek(int(offset) + 2 * dim * 35)
            rows = [[struct.unpack("<f", b"\0\0" + f.read(2))[0] for _ in range(dim)] for _ in range(2)]
            dot = lambda x, y: sum(a*b for a, b in zip(x, y))
            x, y = rows
            scores.append(dot(x, y) / sqrt(dot(x, x) * dot(y, y)))
    for key, expected in zip(WEIGHTS, [*scores, sum(scores)/2]):
        for maximum in (False, True):
            with worker(command(key, maximum)) as p:
                rows = packed(p, [[35], [36], [35, 36], [36, 35]], [35, 36, 36, 35])
                for got, want in zip(rows, [1, expected] + [1 if maximum else 1+expected]*2):
                    require(abs(got[0] - want) < 1e-6, "cosine")
    print("PASS self, cross, pooling and BF16 reference")


def pilot(t, command):
    for maximum in (False, True):
        for name in WEIGHTS:
            print("table", name, "pool", "max" if maximum else "sum")
            results = []
            with worker(command(name, maximum)) as p:
                def score(x, y):
                    return packed(p, x, y)

                trial(t, next(cases("pilot"))[1], score, prepare)
                for i, q, truth in cases("pilot"):
                    raw = trial(t, q, score, prepare)
                    print(i, "truth", truth, "answer", raw[1], "ms %.4f" % raw[2])
                    results.append((truth, {"native": raw}))
            summarize(results, ["native"])


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    t = verify(root)
    with TemporaryDirectory(dir="build/capture") as tmp:
        command = compile_tables(root, Path(tmp))
        check_math(command)
        pilot(t, command)
