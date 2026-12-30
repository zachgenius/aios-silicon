"""E314–315. Test score-call elimination under an exact final-answer contract."""
from collections import Counter
from dataclasses import replace
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from tokenizers import Tokenizer

import vm_choices as vm
from qwen import SHA, check

FRESH = "3c408a0437eb1215ab526c91f5e09e96610d79d11cea9fdf39da59431322b7a2"
PROGRAM = "ce204067192604979282572e97723f4e97f70cf0a1e94c1f43b95cf31169bdcb"
POLICIES = {"symbolic":0, "partial":14, "neural":128, "routed":None}


def holdout():
    path = vm.VM/"fixtures/holdout.tsv"
    check(vm.digest(path)==FRESH,"changed holdout")
    vocab = vm.vocabulary()
    items = [line.split("\t") for line in path.read_text().splitlines()]
    old = {i for name in vm.FIXTURES for job,_,_ in vm.panel(name) for i in job.ids}
    check(len(items)==len({name for name,_,_ in items})==16,"holdout names")
    rng = random.Random(315)
    cases = []
    for start in range(0,16,4):
        kit = items[start:start+4]
        for pair in vm.PAIRS:
            order = list(range(4))
            rng.shuffle(order)
            ids = tuple(vocab["Ġ"+kit[i][0]] for i in order)
            check(not old.intersection(ids),"held-out names")
            x,y = divmod(pair,4)
            clues = (kit[x][2],kit[y][2])
            desc = [kit[i][1] for i in order]
            prior = tuple(s for c in clues for s in vm.overlap(c,desc))
            check(not any(prior),"unintended overlap")
            prompts = tuple("To "+c+", I would use a" for c in clues)
            job = vm.Job(ids,tuple(i+1 for i in order),5,prompts,prior)
            cases.append((job,4*order.index(x)+order.index(y),start//4))
    rng.shuffle(cases)
    return cases


def work(paths,mask):
    """Unique token nodes and ideal parallel depth, with sharing only inside a request."""
    live = [path for i,path in enumerate(paths) if mask & (1<<i)]
    nodes = {p[:j] for p in live for j in range(1,len(p)+1)}
    return len(nodes),max(map(len,live),default=0)


def winner(job,scores):
    return next((p for p in vm.rank(scores) if job.allowed(p)),16)


def certificate(job,scores):
    """Exhibit two completions with different feasible winners for each necessary slot.

    No assumptions about the distribution of the missing logits. Witnesses need
    only be admissible FP32 scores at the verifier interface. They are not
    predictions about the checkpoint. Fail closed if the proof is inconclusive.
    """
    check(len(set(job.ids))==4 and len(set(job.prompts))==2,"distinct score inputs")
    legal = [p for p in vm.PAIRS if job.allowed(p)]
    if len(legal)<=1:
        return 0
    needed = 0
    for role in range(2):
        choices = sorted({divmod(p,4)[role] for p in legal})
        check(len(choices)>1,"unsupported fixed coordinate")
        alternatives = []
        for index in choices[:2]:
            other = list(scores)
            other[4*role:4*role+4] = [4096.0 if j==index else -4096.0 for j in range(4)]
            alternatives.append(winner(job,other))
        check(len(set(alternatives))==2,"inconclusive witness")
        needed |= 1<<role
    return needed


def replay(name,cases,records):
    tokenizer = Tokenizer.from_file("build/qwen/tokenizer.json")
    counts = Counter()
    success_costs = {"nodes":[], "depth":[]}
    check(set(records)==set(POLICIES)-({"routed"} if name=="pilot" else set()),"policy coverage")
    check(all(len(rows)==len(cases) for rows in records.values()),"case coverage")
    for i,(job,gold,_) in enumerate(cases):
        paths = tuple(tuple(tokenizer.encode(p,add_special_tokens=False).ids) for p in job.prompts)
        check(paths[0]!=paths[1] and sum(map(len,paths))+2<=128,"score inputs")
        scores = tuple(map(vm.f32,records["neural"][i][-8:]))
        # The proof uses only the cost/identity rules and observed scores, never the label.
        required = certificate(job,scores)
        full = winner(job,scores)
        cost = [work(paths,mask) for mask in range(4)]
        same,correct = [],[]
        for mask in range(4):
            values = [scores[j] if mask & (1<<(j//4)) else job.prior[j] for j in range(8)]
            decision = winner(job,values)
            if decision==gold:
                correct.append(mask)
            if decision==full:
                same.append(mask)
        check(required in same,"elimination changed selection")
        counts["raw"] += sum(map(len,paths))
        counts["calls"] += required.bit_count()
        for column,label in enumerate(("nodes","depth")):
            if correct:
                success_costs[label].append(min(cost[m][column] for m in correct))
            if job.allowed(gold):
                counts["eligible_"+label] += cost[3][column]
            counts[label] += cost[3][column]
            counts["required_"+label] += cost[required][column]
            # Outcome-aware oracle can select a different mask for each metric.
            counts["oracle_"+label] += min(cost[m][column] for m in same)
        counts["eligible"] += job.allowed(gold)
        for policy,rows in records.items():
            row = rows[i]
            cap = POLICIES[policy]
            cap = vm.route(job.prior) if cap is None else cap
            check(row[:2]==["result",str(i)],"request order")
            visited = replace(job,allowance=cap).verify(row)
            mask = remaining = 0
            for r,path in enumerate(paths):
                if remaining+len(path)<=cap:
                    remaining += len(path)
                    mask |= 1<<r
            check((mask,remaining)==tuple(map(int,row[6:8])),"score charge")
            check(all(vm.bits(float(row[-8+j]))==vm.bits(scores[j]) for j in range(8)
                      if mask & (1<<(j//4))),"score drift")
            check(job.allowed(visited[-1]),"infeasible decision")
            counts[policy] += visited[-1]==gold
            counts[policy+"_nodes"] += cost[mask][0]
            counts[policy+"_restores"] += len(visited)-1
    print(name,"jobs",len(cases),"eligible",counts["eligible"],"raw positions",counts["raw"],
          "necessary calls",counts["calls"],"of",2*len(cases))
    for policy in records:
        print(name,policy,"intent hits",counts[policy],"nodes",counts[policy+"_nodes"],
              "restores",counts[policy+"_restores"])
    for metric in ("nodes","depth"):
        # Even granting free symbolic decisions everywhere else, how much
        # work would a label-aware controller need to retain the same hit count?
        target = counts["neural"]
        check(len(success_costs[metric])>=target,"lost a correct decision")
        counts["equal_hits_"+metric] = sum(sorted(success_costs[metric])[:target])
        print(name,metric,"grouped",counts[metric],"required",counts["required_"+metric],
              "oracle",counts["oracle_"+metric],"eligible only",counts["eligible_"+metric],
              "equal hits oracle",counts["equal_hits_"+metric])
    return counts


def load(path,name):
    lines = path.read_text().splitlines()
    check(lines[-1]=="Suite exit=0" and "choose "+PROGRAM in lines,"trace identity")
    fixture = vm.FIXTURES[name] if name in vm.FIXTURES else ("holdout",FRESH)
    check("fixture "+" ".join(fixture) in lines,"fixture")
    check(any("Apple M3 Max" in s and SHA in s for s in lines),"model identity")
    records = {}
    for line in lines:
        if " result," in line:
            policy,raw = line.split()
            records.setdefault(policy,[]).append(raw.split(","))
    n = len(records["neural"])
    check(lines.count(f"vm submissions={n} waits={n}")==len(records),"submission history")
    if name=="holdout":
        for policy in POLICIES:
            found = [s.split() for s in lines if s.startswith("cold batch "+policy+" ")]
            check(len(found)==1 and len(found[0])==10 and 0<float(found[0][5])<180 and
                  int(found[0][-1])>0,"batch time or memory")
    print("source",path,vm.digest(path))
    return records


def fresh(cases):
    exe = vm.BUILD/"run"
    check(vm.digest(vm.IMAGE)==PROGRAM,"bytecode")
    print("choose",PROGRAM)
    print("fixture holdout",FRESH)
    print("worker",vm.digest(exe))
    records = {}
    for policy,cap in POLICIES.items():
        data = "".join(j.request()+"\n" for j,_,_ in vm.policy_cases(cases,cap))
        start = time.perf_counter()
        p = subprocess.run(["/usr/bin/time","-l",exe,"gpu",vm.IMAGE],input=data,text=True,
                           capture_output=True,timeout=180)
        elapsed = time.perf_counter()-start
        check(p.returncode==0,p.stderr[-600:])
        check(f"vm submissions={len(cases)} waits={len(cases)}" in p.stderr,"submission count")
        for line in p.stderr.splitlines():
            if "Apple M3 Max" in line or line.startswith("vm submissions="):
                print(line)
        rss = re.search(r"(\d+)\s+maximum resident set size",p.stderr)
        check(rss and int(rss[1])>0,"process memory")
        print("cold batch",policy,"wall seconds",round(elapsed,5),"peak RSS bytes",rss[1])
        records[policy] = [line.split(",") for line in p.stdout.splitlines()]
        for row in records[policy]:
            print(policy,",".join(row))
    return records


if __name__=="__main__":
    stage, = sys.argv[1:]
    if stage in ("verifier_replay","verifier_audit"):
        for name in ("pilot","challenge","ambiguity"):
            path = Path(f"results/2026-12-23-vm-{name}.txt")
            replay(name,list(vm.panel(name)),load(path,name))
    if stage in ("verifier_fresh","verifier_audit"):
        cases = holdout()
        path = Path("results/2026-12-25-e315-holdout.txt")
        replay("holdout",cases,fresh(cases) if stage=="verifier_fresh" else load(path,"holdout"))
    print("PASS final selections, search order, independent witnesses, request-local work and controls")
