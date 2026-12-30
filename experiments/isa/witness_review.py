"""Replay native candidates and charge all submitted lanes. No Python evaluation of proposals."""
from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
import re
import sys
from time import perf_counter

from witness import (check, sha, target, tokenizer, request, TASKS, EXAMPLES, DOMAIN, SEEDS,
                     WORKER, WEIGHTS)

CAPTURE = Path("results/2026-12-25-e316-branches.txt")
DIGEST = "ad61a2f188513c7987b22e6cd46ba8a9dc7c7d3d41a885f9a2089b75c344ee30"
PUNCT = " -_."
OPS = ("strip","lower","upper")+tuple((a,b) for a in PUNCT for b in ["",*PUNCT])
METHOD = re.compile(
    r"""\.(?:(strip|lower|upper)\(\s*\)|replace\(\s*(['"])([ _.-])\2\s*,\s*(['"])([ _.-]?)\4\s*\))""")


def parse(line):
    ops = []
    line = line.rstrip()
    while line and len(ops)<4:
        m = METHOD.match(line)
        if not m:
            return None
        ops.append(m[1] or (m[3],m[5]))
        line = line[m.end():]
    return tuple(ops) if ops and not line else None


def apply(op,s):
    if op=="strip":
        return s.strip()
    if op=="upper":
        return s.upper()
    if op=="lower":
        return s.lower()
    return s.replace(*op)


def accepts(ops,expected):
    if not ops:
        return False
    for s,answer in zip(DOMAIN,expected,strict=True):
        for op in ops:
            s = apply(op,s)
        if s!=answer:
            return False
    return True


def symbolic(task,expected):
    # Independent BFS. Retain the shortest representative of each distinct
    # example vector. This heuristic can merge answers outside the examples.
    goal = tuple(target(task,s) for s in EXAMPLES)
    frontier = deque([((),EXAMPLES)])
    seen = {EXAMPLES}
    attempts = unique = 0
    while frontier:
        prefix,values = frontier.popleft()
        for op in OPS:
            attempts += 1
            nxt = tuple(apply(op,v) for v in values)
            if nxt in seen:
                continue
            seen.add(nxt)
            unique += 1
            proposal = prefix+(op,)
            if nxt==goal and accepts(proposal,expected):
                return unique,attempts,True
            if len(proposal)<4:
                frontier.append((proposal,nxt))
    return unique,attempts,False


@dataclass(frozen=True)
class Outcome:
    stop: int
    hit: bool
    parsed: bool


def verify(tokens,t,seed,expected,prefix=False):
    # Original contract requires a newline. The secondary diagnostic also
    # considers a complete method chain before the line is finished.
    parsed = False
    for j in range(1,len(tokens)+1):
        text = seed+t.decode(tokens[:j],skip_special_tokens=False)
        line,sep,_ = text.partition("\n")
        if prefix:
            for k,ch in enumerate(line):
                if ch==")":
                    ops = parse(line[:k+1])
                    parsed |= bool(ops)
                    if accepts(ops,expected):
                        return Outcome(j,True,True)
        if sep:
            ops = parse(line)
            return Outcome(j,accepts(ops,expected),parsed or bool(ops))
    return Outcome(len(tokens),False,parsed)


def schedule(lanes,interval):
    """Rows, dependency rounds, submissions, overshoot beyond stop, success."""
    check(len(lanes)==4 and interval in (1,2,4,8,16) and
          all(1<=p.stop<=16 for p in lanes),"bounds")
    active = list(lanes)
    rows = rounds = commands = excess = 0
    while active:
        commands += 1
        rows += interval*len(active)
        rounds += interval
        closed = [p for p in active if p.stop<=rounds]
        hit = any(p.hit for p in closed)
        first = min((p.stop for p in closed if p.hit),default=rounds)
        excess += sum(rounds-min(first,p.stop) for p in active)
        if hit:
            return rows,rounds,commands,excess,True
        active = [p for p in active if p.stop>rounds]
    return rows,rounds,commands,excess,False


def records(path,t):
    raw = path.read_bytes()
    check(sha(raw)==DIGEST,"retained trace identity")
    lines = raw.decode().splitlines()
    check(lines[-1]=="Suite exit=0","trace status")
    tag = "native "+WORKER+" "+WEIGHTS+" seeds "+" ".join(SEEDS)
    start = lines.index(tag)+1
    check(len(lines)==start+4*len(TASKS)+2,"coverage")
    for i,task in enumerate(TASKS):
        offset = start+4*i
        job,prime,memory,trial = [s.split() for s in lines[offset:offset+4]]
        check(job[:4]==["request",str(i),sha(request(t,task)),"process_ms"],"request identity")
        check(prime[:2]==["prime","256"] and memory[0]=="bytes" and
              trial[:4]==["trial","0","4","2"] and len(trial)==71,"coverage")
        before,gpu = [float(x.split("=")[1]) for x in prime[2:]]
        wall,device,encode = map(float,trial[4:7])
        elapsed = float(job[4])
        check(0<gpu<=before and 0<device<=wall and 0<encode<=wall and
              before+wall<=elapsed and math.isfinite(elapsed),"clocks")
        mem = {k:int(v) for k,v in (s.split("=") for s in memory[1:])}
        check(mem["cache"]==320*229376 and mem["peak_footprint"]>=mem["footprint"]>0,"memory")
        ids = [int(v) for v in trial[7:]]
        check(all(0<=x<151669 for x in ids),"token bounds")
        yield task,[ids[j:j+16] for j in range(0,64,16)],(before,wall,elapsed,mem["peak_footprint"])


def report(panel):
    solved = set()
    for interval in (1,2,4,8,16):
        plans = [schedule(p,interval) for p in panel]
        hits = {j for j,p in enumerate(plans) if p[-1]}
        if interval==1:
            solved = hits
            baseline = sum(p[0] for p in plans)
        check(hits==solved,"changed success set")
        print("interval",interval,"rows rounds commands overshoot hits",*map(sum,zip(*plans)))
    # Match all successes. This optimistic controller knows in advance which
    # lane finishes first. On misses it can omit every decode row.
    winners = sum(min(p.stop for p in panel[j] if p.hit) for j in solved)
    prefill = 256*len(panel)
    print("successful requests",sorted(solved),"clairvoyant rows",winners,
          "baseline prefill rows",prefill,"logical position ratio",
          round((prefill+baseline)/(prefill+winners),4) if solved else "undefined (no successes)")
    return solved


def main(path):
    t = tokenizer()
    full,early,small,all_bfs,stats = [],[],set(),set(),[]
    elapsed = 0
    for i,(task,tapes,timing) in enumerate(records(path,t)):
        expected = tuple(target(task,s) for s in DOMAIN)
        start = perf_counter()
        num,attempts,found = symbolic(task,expected)
        elapsed += perf_counter()-start
        if found:
            all_bfs.add(i)
            if num<=64:
                small.add(i)
        for output,partial in ((full,False),(early,True)):
            output.append([verify(seq,t,s,expected,partial) for seq,s in zip(tapes,SEEDS,strict=True)])
        print("case",i,"BFS unique attempts hit",num,attempts,int(found),"newline stops",
              *(str(o.stop)+("+" if o.hit else "-" if o.parsed else "?") for o in full[-1]),
              "prefix hits",*(o.stop if o.hit else 0 for o in early[-1]))
        stats.append(timing)
    a,b,c,d = zip(*stats)
    print("measured capture ms prime expansion process",*(round(sum(v),3) for v in (a,b,c)),
          "peak footprint bytes",max(d))
    print("BFS first 64 unique",sorted(small),"example dedup",sorted(all_bfs),"CPU ms",round(1000*elapsed,3))
    for label,panel in (("newline",full),("exploratory prefix",early)):
        print(label,"parseable",sum(o.parsed for p in panel for o in p))
        wins = report(panel)
        print("additional vs bounded",sorted(wins-small),"vs example dedup",sorted(wins-all_bfs))
    print("PASS frozen tasks, exact finite verifier and equal-success scheduler replay")


if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else CAPTURE)
