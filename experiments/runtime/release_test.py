"""Black box release test. Use only the exported files and the tokenizer dependency."""
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from comparison import check, infer


def test(root, old, branch=None):
    root = root.resolve()
    check((root/"gpu/data.bin").samefile(root/"text/data.bin"), "duplicate parameter storage")
    for binary in ("gpu/panel","text/window"):
        libs = subprocess.check_output(["otool","-L",root/binary],text=True)
        print(libs)
        check("Metal.framework" in libs and all(s not in libs.lower() for s in
              ("coreml", "torch", "mlx.framework", "libllama", "ggml")), "linked libraries")
    # Deliberately contradictory votes must never be turned into a rule.
    class Dummy:
        def encode(self, x, **kw):
            self.ids = [1]
            return self

    votes = [[0,1,0,0],[1,0,0,0],[1,0,0,0],[0,1,0,0]]
    check(infer(Dummy(), lambda *_: votes, "Choose one", "unit")["status"] == "uncertain", "conflict")
    examples = (root/"requests.jsonl").read_text().splitlines()
    contrast = json.loads((old/"contrast.jsonl").read_text().splitlines()[0])
    context = json.dumps(dict(task="assign", **contrast))
    bad = ["{", "x"*70000, '{"task":"assign","task":"generate"}',
           '{"task":"compare","op":"min","items":{"x":true,"b":0}}',
           '{"task":"generate","prompt":"a","tokens":65}',
           '{"task":"generate","prompt":"a","tokens":true}',
           '{"task":"generate","prompt":"<|im_end|>","mode":"chat"}',
           '{"task":"run","expression":["neg","a"],"inputs":[{"a":1},{"b":2}]}']
    conflict = '{"task":"learn","examples":[{"x":{"a":1},"y":1}],"inputs":[{"a":-3}]}'
    tie = '{"task":"compare","op":"min","items":{"x":1,"y":1}}'
    other = '{"task":"generate","prompt":"How are you?","mode":"chat","tokens":1}'
    lines = examples + [context, context, examples[3], conflict, tie] + bad + [other]*62 + [examples[5]]
    start = perf_counter()
    legacy = [sys.executable,"-B",root/"engine.py"]
    command = ([sys.executable,"-B",Path(__file__).resolve().with_name("branch_engine.py"),
                root,branch.resolve()] if branch is not None else legacy)
    with subprocess.Popen(command, cwd="/", stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        proc.stdin.write((lines[0]+"\n").encode())
        proc.stdin.flush()
        first = proc.stdout.readline()
        first_ms = (perf_counter()-start)*1000
        rest, err = proc.communicate(("\n".join(lines[1:])+"\n").encode(), timeout=180)
        print("startup including first assignment ms", first_ms, "stderr tail", err[-450:])
        check(proc.returncode == 0, "service exit")
    out = [json.loads(x) for x in (first+rest).splitlines()]
    check(len(out) == len(lines), "framing")
    for i,v in enumerate(out[:12]):
        print("response", i, v)
    check(out[0]["answer"] == ["comet","sky","earth","space"] and out[2]["panel_starts"] == 0, "planner")
    check([a["value"] for a in out[1]["answers"]] == [10,0] and out[2]["answers"][0]["value"] == 58, "program")
    check([out[i]["winners"] for i in (3,4,9)] == [["west"],["east"],["west"]] and
          [out[i]["cache_hit"] for i in (3,4,9)] == [False,True,True], "stale rule")
    check(out[5]["text"].strip().startswith("Rome") and out[6]["text"].strip() == "Berlin", "generation")
    check(out[7]["status"] == "ok" and out[7]["answer"] == out[8]["answer"], "context")
    check(out[10]["answers"] == [dict(status="ambiguous")] and out[11]["status"] == "tie", "abstain")
    check(all(x["status"] == "invalid" for x in out[12:12+len(bad)]), "invalid requests")
    check(all(x["ids"] == out[-2]["ids"] for x in out[-63:-1]), "chat isolation")
    check(out[-1]["ids"] == out[5]["ids"] and out[-1]["text_starts"] == 2 and
          out[-1]["panel_starts"] == 1, "worker rollover")
    print("PASS external runtime",len(lines),"frames, bad requests",len(bad),"rollover",out[-1])
    if branch is not None:
        questions = [dict(json.loads(examples[3]),unit=f"meters at site {j}") for j in range(65)]
        payload = "".join(json.dumps(x)+"\n" for x in questions+questions[:1]).encode()
        def answers(cmd):
            run = subprocess.run(cmd,cwd="/",input=payload,capture_output=True,check=True,timeout=100)
            rows = [json.loads(line) for line in run.stdout.splitlines()]
            require = len(rows)==66 and rows[63]["panel_starts"]==1 and rows[64]["panel_starts"]==2
            check(require and not any(r["cache_hit"] for r in rows),"panel rollover or FIFO eviction")
            for row in rows:
                del row["ms"]
            check(rows[0]["margins"]==rows[-1]["margins"],"replayed margins")
            return rows
        check(answers(legacy)==answers(command),"E499 parity")
        print("PASS exact responses including margins, 66 misses, FIFO eviction and panel rollover")


if __name__ == "__main__":
    test(*map(Path, sys.argv[1:]))
