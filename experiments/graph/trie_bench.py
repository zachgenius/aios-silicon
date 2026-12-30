"""Four-way selected logits with exact input sharing. No answer cache."""
from contextlib import ExitStack
import hashlib
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns

from panel import packed
from panel_bench import external, CONTROL
from reason import verify, worker, digest
from matching import require

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "runtime"))
from fixtures import PILOT
from comparison import role


def workload(t, fresh=False):
    if not fresh:
        for q, unit, _ in PILOT:
            yield "pilot", *role(t, q, unit)
    names = ("cedar", "amber", "flint", "harbor", "meadow", "lunar") if fresh else ("birch", "copper")
    for i,name in enumerate(names):
        for shape in ("common","nested","short","distinct"):
            rows = []
            for j in range(4):
                tag = ("red","blue","yellow","green")[j]
                side = ("north","south")[j//2]
                if shape == "common":
                    text = (f"Read the following record from the {name} observatory. "
                            "An object remains visible during twilight but disappears when the sky darkens. "
                            f"Which description is most consistent with a {tag} signal? Answer:")
                elif shape == "nested":
                    text = (f"The {name} shipping company recorded a temperature at its "
                            f"{side} terminal. Which of the following shipments came from the {tag} warehouse? Answer:")
                elif shape == "short":
                    text = f"From {name}, via {tag}. Destination:"
                else:
                    text = (f"{tag} crates left the {name} terminal yesterday. An inspector logged each crate "
                            f"at the {side} gate before unloading. Which report names the correct arrival time? Answer:")
                rows.append(t.encode(text, add_special_tokens=False).ids)
            yield shape,rows,[t.encode(" "+k,add_special_tokens=False).ids[0] for k in "ABCD"]


def counts(rows):
    n = sum(map(len,rows))
    common = 0
    for chars in zip(*rows):
        if len(set(chars)) != 1 or common+1 == min(map(len,rows)):
            break
        common += 1
    return n,n-3*common,len({tuple(row[:j+1]) for row in rows for j in range(len(row))})


def run(t, commands, fresh=False, labeled=None):
    samples = list(workload(t,fresh)) if labeled is None else labeled[0]
    print("sample digest",hashlib.sha256(repr(samples).encode()).hexdigest())
    for direction in (1,-1):
        with ExitStack() as stack:
            processes = {}
            for name in list(commands)[::direction]:
                start = perf_counter_ns()
                p = processes[name] = stack.enter_context(worker(commands[name]))
                packed(p,*samples[0][1:])
                print("startup", name, (perf_counter_ns()-start)/1e6)
            results = {}
            correct = {k:0 for k in commands}
            for i in list(range(len(samples)))[::direction]:
                shape, rows, options = samples[i]
                names = list(commands)
                names = (names[i%len(names):]+names[:i%len(names)])[::direction]
                times, answers = {}, {}
                for name in names:
                    start = perf_counter_ns()
                    answers[name] = packed(processes[name],rows,options)
                    times[name] = (perf_counter_ns()-start)/1e6
                for name, answer in answers.items():
                    if not name.startswith("llama"):
                        require(answer == answers["original"], f"native score mismatch {name} {i}")
                top = lambda a: [max(range(4),key=x.__getitem__) for x in a]
                print("trial",direction,i,shape,"rows",counts(rows),times,
                      "argmax",{k:top(v) for k,v in answers.items()})
                if labeled is not None:
                    targets = labeled[1][i]
                    print("target",i,targets)
                    for name in commands:
                        correct[name] += sum(a==b for a,b in zip(top(answers[name]),targets))
                results.setdefault(shape,[]).append(times)
            if labeled is not None:
                print("correct of",4*len(samples),direction,correct)
            for shape, group in [*results.items(),("all",sum(results.values(),[]))]:
                if fresh:
                    for control in ("original","llama_shared","llama_trie"):
                        ratios = [x["selected"]/x[control] for x in group]
                        print("gate",direction,shape,control,"ratio",round(median(ratios),5),
                              "wins",sum(x<1 for x in ratios),"of",len(group),"pass",median(ratios)<=0.8)
                for name in commands:
                    ms = [x[name] for x in group]
                    ratios = [x[name]/x["llama_shared"] for x in group]
                    print("median",direction,shape,name,round(median(ms),4),"ratio",round(median(ratios),4),
                          "by20",sum(x<=20 for x in ms),"of",len(group))


if __name__ == "__main__":
    image, compiler, package = (Path(x).resolve() for x in sys.argv[1:4])
    mode = sys.argv[4]
    tok = verify(image)
    with TemporaryDirectory(dir="build/capture") as temp:
        tmp = Path(temp).resolve()
        control = external(tmp)
        original = package/"gpu/panel"
        print("original",digest(original))
        commands = {"original":[original], "llama_shared":[control,"shared",CONTROL],
                    "llama_batch":[control,"batch",CONTROL]}
        if mode != "baseline":
            from trie_build import build
            exe = build(image,compiler,tmp)
            commands.update(pack=[exe,"pack"],share=[exe,"share"])
        if mode == "rows":
            del commands["llama_batch"],commands["pack"]
            commands["rows"] = [exe,"rows"]
        if mode == "attention":
            del commands["llama_batch"],commands["pack"],commands["share"]
            commands.update(rows=[exe,"rows"],compact=[exe,"compact"])
        if mode == "tiles":
            del commands["llama_batch"],commands["pack"],commands["share"]
            commands["compact"] = [exe,"compact"]
            for r,c in ((1,1),(1,2),(2,1)):
                name = f"tile{16*r}x{16*c}"
                dst = tmp/name
                dst.mkdir()
                commands[name] = [build(image,compiler,dst,(r,c)),"compact"]
        if mode == "layout":
            del commands["llama_batch"],commands["pack"],commands["share"]
            for name,r,fragment in (("direct",1,False),("packed16",1,True),("packed32",2,True)):
                dst = tmp/name
                dst.mkdir()
                commands[name] = [build(image,compiler,dst,(r,1),fragment),"compact"]
        if mode == "moves":
            del commands["llama_batch"],commands["pack"],commands["share"]
            for name,fragment,moves in (("packed",True,False),("moved",True,True),("plain",False,True)):
                dst = tmp/name
                dst.mkdir()
                commands[name] = [build(image,compiler,dst,(1,1),fragment,moves),"compact"]
        if mode == "activation":
            del commands["llama_batch"],commands["pack"],commands["share"]
            commands["llama_trie"] = [control,"trie",CONTROL]
            for name in ("moved","staged"):
                dst = tmp/name
                dst.mkdir()
                commands[name] = [build(image,compiler,dst,(1,1),True,True,name=="staged"),"compact"]
        run(tok,commands)
