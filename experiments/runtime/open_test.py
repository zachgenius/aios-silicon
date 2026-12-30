"""Same token inputs, fixed work through EOS, reversed order, no answer checker in deployment."""
from pathlib import Path
from select import select
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from comparison import check
from fixtures import FINAL, FRESH, OPEN
from generation import brief, generate, prompt_ids, result

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "graph"))
from long_bench import build_controls
from reason import worker, verify


def external(p, ids, count):
    p.stdin.write((f"{count} {len(ids)} " + " ".join(map(str, ids)) + "\n").encode())
    p.stdin.flush()
    check(select([p.stdout], [], [], 120)[0], "control timeout")
    fields = p.stdout.readline(8192).split()
    check(len(fields) == 2+count, "control output")
    return list(map(int, fields[2:]))


def norm(s):
    return s.strip().partition("\n")[0].strip().rstrip(".").casefold()


def run(image, tmp, cases, style):
    t = verify(image)
    print("style", style)
    count = 12
    inputs = [prompt_ids(t, brief(q) if style in ("brief", "prefix") else "Reply only with the answer, without explanation.\n" + q, True, count, style == "prefix")
              for q, _ in cases]
    backends = [("native", [image / "window", "single"], generate), ("llama", [tmp / "default"], external)]
    seen = {}
    for direction in (1, -1):
        for name, cmd, submit in backends[::direction]:
            cold = perf_counter()
            with worker(cmd) as p:
                submit(p, prompt_ids(t, "Hello", True, count), count)
                print("first_request_ms", name, (perf_counter()-cold)*1000)
                times, correct = [], 0
                for i in list(range(len(inputs)))[::direction]:
                    start = perf_counter()
                    ids = submit(p, inputs[i], count)
                    times.append((perf_counter()-start)*1000)
                    out = result(t, ids)
                    check(seen.setdefault((name,i), out) == out, "visible answer drift")
                    answer = norm(out["text"]) == norm(cases[i][1])
                    correct += answer
                    print("answer", direction, name, i, answer, round(times[-1],3), out)
                print("summary", direction, name, "correct", correct, "of", len(inputs),
                      "median wall ms", median(times), "sum_ms", sum(times))
    print("identical visible responses", sum(seen["native",i] == seen["llama",i] for i in range(len(inputs))))


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        build_controls(Path(tmp))
        if sys.argv[2:] == ["--prefix"]:
            for style in ("plain", "prefix"):
                run(Path(sys.argv[1]), Path(tmp), FINAL, style)
        elif sys.argv[2:] == ["--paired"]:
            for style in ("plain", "brief"):
                run(Path(sys.argv[1]), Path(tmp), FRESH, style)
        else:
            run(Path(sys.argv[1]), Path(tmp), OPEN, "plain")
