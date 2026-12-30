"""E318. Compile the finite grammar without seeing requests, labels or model responses."""
from collections import defaultdict, deque
import json
from pathlib import Path
from statistics import median
from time import perf_counter

from witness import DOMAIN, EXAMPLES, TASKS, check, sha, target
from witness_review import OPS, accepts, apply

POSITIONS = tuple(DOMAIN.index(s) for s in EXAMPLES)


def representatives():
    # Equal vectors remain equal after any allowed deterministic unary suffix.
    # BFS retains the shortest chain and hence the largest remaining depth.
    seen = set()
    frontier = deque([((),DOMAIN)])
    while frontier:
        chain,values = frontier.popleft()
        for i,op in enumerate(OPS):
            state = tuple(apply(op,s) for s in values)
            if state in seen:
                continue
            seen.add(state)
            path = chain+(i,)
            yield tuple(state[j] for j in POSITIONS),path
            if len(path)<4:
                frontier.append((path,state))


def interpret(path):
    return tuple(OPS[i] for i in path)


def compile_index():
    entries = defaultdict(list)
    for key,path in representatives():
        entries[key].append(path)
    # Portable payload stores only example keys and operation indices.
    return json.dumps(list(entries.items()),separators=(",",":")).encode()


def load(blob):
    return {tuple(key):paths for key,paths in json.loads(blob)}


def resolve(paths,expected):
    for i,path in enumerate(paths,1):
        if accepts(interpret(path),expected):
            return tuple(path),i
    raise ValueError("no verified representative")


def lazy(jobs):
    # Stronger than restarting BFS for every job. Cache only grammar-derived
    # states across jobs. The labels never enter the index.
    entries = defaultdict(list)
    pending = representatives()
    answers = []
    for key,expected in jobs:
        def candidates():
            yield from entries[key]
            for k,path in pending:
                entries[k].append(path)
                if k==key:
                    yield path
        answers.append(resolve(candidates(),expected))
    return answers


def clock(fn,*args):
    start = perf_counter()
    value = fn(*args)
    return value,(perf_counter()-start)*1000


def main():
    blob,build = clock(compile_index)
    artifact = Path("build/isa/witness-index.json")
    artifact.write_bytes(blob)
    table,loading = clock(lambda:load(artifact.read_bytes()))
    print("index bytes",len(blob),"sha",sha(blob),"signatures",len(table),
          "functions",sum(map(len,table.values())),"collisions",sum(len(v)>1 for v in table.values()),
          "largest bucket",max(map(len,table.values())))
    print("build ms",round(build,3),"load ms",round(loading,3))
    jobs = []
    for task in TASKS:
        key = tuple(target(task,s) for s in EXAMPLES)
        expected = tuple(target(task,s) for s in DOMAIN)
        jobs.append((key,expected))
    def run():
        return [resolve(table[key],expected) for key,expected in jobs]
    times = []
    for _ in range(5):
        answers,elapsed = clock(run)
        times.append(elapsed)
    ref,demand = clock(lazy,jobs)
    check(answers==ref and len(ref)==16,"lazy and eager witnesses")
    for i,(path,tests) in enumerate(answers):
        check(accepts(interpret(path),jobs[i][1]),"independent validation")
        print("case",i,"program",interpret(path),"verified after",tests,"candidates")
    print("16 jobs resident median ms",round(median(times),4),
          "build + load + first batch ms (write excluded)",round(build+loading+times[0],3),
          "lazy shared search ms",round(demand,3))
    print("PASS full finite-domain agreement and deterministic first witnesses")


if __name__=="__main__":
    main()
