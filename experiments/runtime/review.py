"""Independently recount the frozen releases' outputs and verify their provenance."""
from ast import literal_eval
from collections import defaultdict
from hashlib import file_digest
import json
from pathlib import Path
from statistics import median
import sys

from comparison import check
from fixtures import HELD, OPEN, FRESH, FINAL

RESULTS = Path(__file__).resolve().parents[2] / "results"


def rows(key):
    data = (RESULTS / ("2026-12-27-" + key + ".txt")).read_text().splitlines()
    check(data[2] == "Clean working tree" and data[-1] == "Suite exit=0", "incomplete run")
    return data


def decisions():
    trials = defaultdict(list)
    for line in rows("e492-compare"):
        if line.startswith("trial "):
            t = json.loads(line[6:])
            trials[t["rep"], t["engine"]].append(t)
    check(len(trials) == 4, "trials")
    for key, group in trials.items():
        check([t["question"] for t in group] == [q for q, _, _ in HELD], "questions")
        direct = prepared = missed = 0
        for (_, unit, op), t in zip(HELD, group):
            truth = [1,0,0,1] if op == "max" else [0,1,1,0]
            check(t["unit"] == unit and t["truth"] == truth, "truth")
            direct += sum(x == y for x,y in zip(truth,t["direct"]))
            if t["status"] == "uncertain":
                check(t["prepared"] == [None]*4, "false confidence")
                missed += 4
            else:
                check(t["op"] == op and t["prepared"] == truth, "failed reversal")
                prepared += 4
        print("comparison",key,direct,prepared,missed)
        check((direct, prepared, missed) == (32,56,8), "comparison counts")
    n = 0
    for line in rows("e498-service"):
        if not line.startswith("measurements "):
            continue
        _,order,name,data = line.split(" ",3)
        samples = literal_eval(data)
        check(sorted((j,i) for j,i,_,_ in samples) == [(j,i) for j in range(4) for i in range(16)], "coverage")
        check(all(ok == (i not in (6,7)) and ms > 0 for j,i,ok,ms in samples), "decisions")
        wins = sum(ok and ms<=20 for j,i,ok,ms in samples)
        print("service",order,name,"by20",wins,"post-first ms",sum(x[3] for x in samples[1:]))
        n += 1
    check(n == 4, "service orders")


def answers(key, cases, styles):
    style = "plain"
    outputs = defaultdict(dict)
    times = defaultdict(list)
    for line in rows(key):
        if line.startswith("style "):
            style = line.split()[1]
        if line.startswith("answer "):
            _,order,backend,i,reported,ms,body = line.split(" ",6)
            val = literal_eval(body)
            i = int(i)
            answer = val["text"].strip().split("\n")[0].strip().rstrip(".").casefold()
            check((answer == cases[i][1].casefold()) == (reported == "True"), "answer score")
            check(val["evaluated"] == 12, "generation count")
            k = style,order,backend
            outputs[k][i] = (val,reported)
            times[k].append(float(ms))
    check(len(outputs) == 4*len(styles), "orders")
    for style, expected in styles.items():
        ref = outputs[style,"1","native"]
        for k,v in outputs.items():
            if k[0] != style:
                continue
            check(len(times[k]) == len(v) == 16 and v == ref, "visible answer differences")
            check(sum(x == "True" for _,x in v.values()) == expected, "accuracy")
            print(key,k,expected,"median ms",median(times[k]))


def integrity(root):
    with (root/"index.json").open("rb") as f:
        sha = file_digest(f, "sha256").hexdigest()
    check(any("index "+sha in x for x in rows("e497-release")), "unrecognized index")
    index = json.loads((root/"index.json").read_text())
    for paths, base in ((index["files"],root),(index["source"],Path("models/qwen3"))):
        for name, expected in paths.items():
            with (base/name).open("rb") as f:
                check(file_digest(f,"sha256").hexdigest() == expected, name)
    print("verified",sha,len(index["files"]),"artifacts",len(index["source"]),"sources")


if __name__ == "__main__":
    decisions()
    answers("e494-open", OPEN, {"plain":1})
    answers("e495-paired", FRESH, {"plain":2,"brief":0})
    answers("e496-prefix", FINAL, {"plain":3,"prefix":8})
    integrity(Path(sys.argv[1]))
    print("PASS archival recount and local image integrity")
