"""Run the packaged program outside the repo. Audit live replies, including resets."""
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter

from matching import require
from order_cases import groups, suite
from program import replay


def invoke(dest, entries, policy):
    wire = "".join((x if isinstance(x, str) else json.dumps(x)) + "\n" for x in entries)
    tick = perf_counter()
    p = subprocess.run([sys.executable, "-I", "-B", "-c",
                        "import runpy,sys;sys.path.insert(0,sys.argv.pop(1));"
                        "runpy.run_module('order_service',run_name='__main__')",
                        dest, "--policy", policy], cwd="/", text=True, input=wire, capture_output=True,
                       timeout=180)
    total = (perf_counter()-tick)*1000
    if p.returncode:
        raise RuntimeError(p.stderr[-1500:])
    out = list(map(json.loads, p.stdout.splitlines()))
    require(len(out) == len(entries), "response count")
    print(policy, "jobs", len(out), "wall_ms", round(total, 2), "worker_starts", out[-1]["starts"],
          "median_ms", round(median(x["ms"] for x in out), 4))
    return out


def check(dest):
    entries, truth = [], []
    for repeat in range(2):
        for _, q, answers in groups("test", repeat):
            for _, item, steps, target in suite(q, answers):
                entries.append(dict(words=item.words, clues=item.clues, steps=steps))
                truth.append(list(target))
    for policy in ("table", "route"):
        out = invoke(dest, entries, policy)
        require(out[-1]["starts"] == int(policy == "route"), "worker identity")
        for data, result in zip(entries, out):
            if result["status"] == "ok":
                witness = replay(data["words"], result["initial"], data["steps"])
                require(witness and list(witness) == result["answer"], "request verification")
            else:
                require(policy == "table" and result["status"] == "needs_model", "unexpected status")
        for j in (0, 96):
            hits = [(x["answer"] == y, x["ms"]) for x, y in zip(out[j:j+96], truth[j:j+96])]
            print(policy, "order", j//96, "correct", sum(k for k, ms in hits),
                  "on_time", sum(k and ms <= 20 for k, ms in hits))
            require(sum(k for k, ms in hits) == (71 if policy == "table" else (82 if j == 0 else 85)),
                    "E476 packaged accuracy")
    first, fallback = entries[3], entries[5]
    words = first["words"]
    chain = [["before", a, b] for a, b in zip(words, words[1:])]
    forced = dict(first, steps=chain)
    cycle = dict(first, steps=chain+[["before", words[-1], words[0]]])
    bad = ["{", "[]", dict(first, unexpected=True), dict(first, words=[words[0]]*4),
           dict(first, steps=[["unknown", 0, 1]]), dict(first, steps=[["swap", -1, 0]]),
           dict(first, steps=[["swap", 0, 1]]*33), dict(first, clues=[""]*4)]
    out = invoke(dest, [first, *bad, forced, cycle, first], "table")
    require([x["status"] for x in out] == ["ok"] + ["invalid"]*3 + ["unsupported"]*5 +
            ["ok", "infeasible", "ok"], "malformed request")
    require(out[-3]["route"] == "deduced" and out[-3]["answer"] == list(words), "symbolic path")
    require(out[0]["answer"] == out[-1]["answer"], "isolation")
    # Cross the native 64-request limit with alternating prompts and repeats.
    out = invoke(dest, [entries[5+6*(i%2)] for i in range(65)], "route")
    require(out[63]["starts"] == 1 and out[-1]["starts"] == 2 and
            all(x["answer"] == out[i%2]["answer"] and x["route"] == "decoder"
                for i, x in enumerate(out)), "rollover")
    (dest / "example.jsonl").write_text("".join(json.dumps(x)+"\n" for x in (first, fallback, forced, cycle)))
    print("PASS 384 evaluated replies, eight invalid, deduction, contradiction, isolation, 65 decoder calls")


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve())
