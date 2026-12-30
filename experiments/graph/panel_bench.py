"""Compare complete requests with serial, batched and shared-prefix scoring."""
from contextlib import ExitStack
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

from matching import cases, evaluate, require, solve
from panel import build, packed
from reason import digest, serial, trial, verify, worker

CONTROL = Path("build/capture/perf/compare.gguf")
REPACK = "0e5694b8d66c308be7ddb68a052acf3ede5151db6d4a2ef9879305d3b04ee89f"


def external(tmp):
    require(digest(CONTROL) == REPACK, "BF16 repack")
    exe = tmp / "external"
    cmd = ["xcrun", "clang++", "-std=c++20", "-O3", "-Wno-deprecated-declarations"]
    for lib in ("llama.cpp", "ggml"):
        path = Path("/opt/homebrew/opt") / lib
        cmd += ["-I" + str(path / "include"), "-L" + str(path / "lib")]
    subprocess.run([*cmd, Path(__file__).with_name("panel_control.cpp"), "-lllama",
                    "-lggml", "-lggml-base", "-o", exe], check=True)
    print("external BF16", REPACK, "worker", digest(exe))
    return exe


def bench(root, compiler, tmp):
    t = verify(root)
    native = build(root, compiler, tmp)
    other = external(tmp)
    cmds = {"frozen": [root / "window", "scores"], "native": [native]}
    for name in ("serial", "batch", "shared"):
        cmds[name] = [other, name, CONTROL]
    sample = next(cases("pilot"))[1]
    results = []
    for repeat in range(2):
        with ExitStack() as stack:
            engines = {name: stack.enter_context(worker(cmd)) for name, cmd in cmds.items()}

            def run(name, q):
                fn = serial if name == "frozen" else packed
                return trial(t, q, lambda x, y: fn(engines[name], x, y))

            for name in cmds:
                run(name, sample)
            groups = list(cases("pilot"))
            for k, (i, q, truth) in enumerate(groups):
                order = list(cmds)
                order = order[k % len(order):] + order[:k % len(order)]
                if repeat:
                    order.reverse()
                raw = {name: run(name, q) for name in order}
                require(raw["native"][:2] == raw["frozen"][:2], "native parity")
                print("round", repeat, "case", i, "truth", truth)
                for name in order:
                    rows, path, ms, neural = raw[name]
                    reference = raw["serial"][0]
                    delta = max(abs(a-b) for x, y in zip(rows, reference) for a, b in zip(x, y))
                    print(name, path, "ms %.3f score %.3f delta %.5f" % (ms, neural, delta))
                results.append((truth, raw))
        summarize(results[-len(groups):], list(cmds))


def summarize(results, names):
    for name in names:
        times = [raw[name][2] for _, raw in results]
        wins = sum(raw["native"][2] < raw[name][2] for _, raw in results)
        agree = sum(raw["native"][1] == raw[name][1] for _, raw in results)
        print(name, "n", len(times), "median_ms %.3f max_ms %.3f" % (median(times), max(times)),
              "native_faster", wins, "native_agreement", agree)
        for policy in ("local", "greedy", "exact"):
            scored = [evaluate(solve(raw[name][0], policy), truth) for truth, raw in results]
            print(name, policy, "legal/exact/items", *map(sum, zip(*scored)))


if __name__ == "__main__":
    with TemporaryDirectory(dir="build/capture") as tmp:
        bench(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(tmp).resolve())
