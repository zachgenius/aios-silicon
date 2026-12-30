"""End-to-end comparison. Both processes use the exact exported front end."""
import json
from pathlib import Path
from select import select
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

def check(ok, message):
    if not ok:
        raise ValueError(message)



def serve(root, modules, *control):
    sys.path[:0] = [root, modules]
    if len(control) == 1:
        sys.path.append(str(Path(__file__).resolve().parent))
        from branch_engine import main
        return main(Path(root),Path(control[0]))
    import engine
    engine.verify()
    if control:
        from panel import packed
        from reason import worker

        def score(self, prompts, keys):
            if not self.starts:
                self.gpu = self.stack.enter_context(worker(control))
                self.starts += 1
            self.jobs += 1
            return packed(self.gpu, prompts, keys)

        engine.Session.score = score
    engine.main()


def trial(root, modules, backend, command, order):
    from fixtures import HELD
    args = [sys.executable,"-I","-S","-B",Path(__file__).resolve(),"serve",root,modules,*command]
    start = perf_counter()
    with subprocess.Popen(args,cwd="/",stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
        try:
            def call(d):
                p.stdin.write((json.dumps(d)+"\n").encode())
                p.stdin.flush()
                check(select([p.stdout],[],[],120)[0], "timeout")
                return json.loads(p.stdout.readline())

            check(call(dict(task="compare",op="min",items=dict(a=1,b=0)))["winners"] == ["b"], "ready")
            print("startup through first CPU request",backend,(perf_counter()-start)*1000)
            records = []
            for j, pair in enumerate([(4,9),(9,4),(37,16),(16,37)][::order]):
                for i, (question,unit,op) in list(enumerate(HELD))[::order]:
                    items = dict(zip("AB",pair))
                    answer = (min if op == "min" else max)(items,key=items.get)
                    tick = perf_counter()
                    r = call(dict(task="compare",question=question,unit=unit,items=items))
                    ms = (perf_counter()-tick)*1000
                    check(r["cache_hit"] == (j>0) and r["panel_starts"] == 1, "cache or process")
                    ok = r.get("winners") == [answer]
                    check(ok or r["status"] == "uncertain", "wrong decision")
                    records.append((j,i,ok,ms))
            p.stdin.close()
            check(p.wait(timeout=30) == 0 and not p.stdout.read(), "unexpected output")
        finally:
            if p.poll() is None:
                p.kill()
    print("measurements", order, backend, records)
    print("summary", order, backend, "correct",sum(ok for _,_,ok,_ in records),
          "abstain",sum(not ok for _,_,ok,_ in records),
          "by20",sum(ok and ms<=20 for _,_,ok,ms in records),
          "first_ms",records[0][-1],"miss_median",median(ms for j,_,_,ms in records if not j),
          "hit_median",median(ms for j,_,_,ms in records if j),"total_ms",sum(row[-1] for row in records))


def benchmark(root, tmp, branch=None):
    import tokenizers
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "graph"))
    from panel_bench import external, CONTROL

    modules = tmp / "deps"
    modules.mkdir()
    (modules/"tokenizers").symlink_to(Path(tokenizers.__file__).resolve().parent)
    exe = external(tmp)
    engines = [("native", []), ("llama", [exe,"shared",CONTROL.resolve()])]
    if branch is not None:
        engines.extend([("llama_trie",[exe,"trie",CONTROL.resolve()]),("branches",[branch])])
    for order in (1,-1):
        for name, command in engines[::order]:
            trial(root,modules,name,command,order)


if __name__ == "__main__":
    if sys.argv[1] == "serve":
        serve(*sys.argv[2:])
    else:
        with TemporaryDirectory() as tmp:
            branch = Path(sys.argv[2]).resolve() if len(sys.argv)==3 else None
            benchmark(Path(sys.argv[1]).resolve(),Path(tmp).resolve(),branch)
