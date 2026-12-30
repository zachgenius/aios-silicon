#!/usr/bin/env python3
"""Translate two clues and four options to one bounded, verified RVM1 request."""
import argparse
import json
import re
import subprocess

from pathlib import Path

from vm_choices import BUILD, Job, check, overlap, route, vocabulary


def decision(policy,clues,prior,tried):
    if tried[-1]==16:
        return None,"no_feasible_pair"
    if policy!="never" and len(tried)>1:
        return None,"abstain_price"
    if policy=="evidence":
        exclusion=r"\b(?:not|no|without|avoid|except|instead of|rather than)\b"
        if any(re.search(exclusion,c,re.IGNORECASE) for c in clues):
            return None,"abstain_exclusion"
        if route(prior) or any(a.index(max(a))!=choice for a,choice in
                               zip((prior[:4],prior[4:]),divmod(tried[0],4))):
            return None,"abstain_evidence"
    return tried[-1],"feasible_alternative" if len(tried)>1 else "feasible_first_choice"


def solve(opts):
    check(len(opts.item)==4,"supply exactly four --item arguments")
    names,prices,descriptions=zip(*opts.item)
    check(len(set(names))==4 and all(re.fullmatch("[a-z]+",n) for n in names),
          "item names must be distinct lowercase English words")
    check(all(re.fullmatch("[0-9]{1,5}",n) and 1<=int(n)<=65535 for n in prices),
          "item costs must be integers from 1 to 65535")
    check(0<=opts.cap<=131070 and 0<=opts.forwards<=128,"cap or forwards outside limits")
    check(all(s.strip() and s.isprintable() for s in (*opts.clues,*descriptions)),
          "provide nonempty single-line clues and descriptions")
    prompts=tuple("To "+c+", I would use a" for c in opts.clues)
    check(sum(len(s.encode()) for s in prompts)<=4096,"prompt byte limit")
    big=getattr(opts,"model","0.6b")=="8b"
    root=Path("build/aot/8b") if big else BUILD
    runner=root/("reason" if big else "run")
    vocab=vocabulary(root/"tokenizer.json") if big else vocabulary()
    ids=tuple(vocab.get("Ġ"+name) for name in names)
    check(None not in ids,"each item needs one Qwen token including the leading space")
    prior=tuple(score for c in opts.clues for score in overlap(c,[s.lower() for s in descriptions]))
    cap={"auto":route(prior),"symbolic":0,"neural":128}[opts.policy]
    job=Job(ids,tuple(map(int,prices)),opts.cap,prompts,prior,min(opts.forwards,cap))
    proc=subprocess.run([runner,opts.device,root/"choose.rvm"],text=True,
                        input=job.request()+"\n",capture_output=True)
    if proc.returncode:
        raise ValueError(proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else "VM failed")
    lines=proc.stdout.splitlines()
    check(len(lines)==1,"invalid reply")
    row=lines[0].split(",")
    check(row[:2]==["result","0"],"wrong request")
    attempts=job.verify(row)
    def pair(p):
        return [names[p//4],names[p%4]]
    winner,status=decision(opts.abstain,opts.clues,prior,attempts)
    mask=int(row[6])
    result=dict(status=status,
                first_cost=job.costs[attempts[0]//4]+job.costs[attempts[0]%4],
                answer=pair(winner) if winner is not None else None,
                cost=job.costs[winner//4]+job.costs[winner%4] if winner is not None else None,
                cap=job.cap,attempts=[pair(p) for p in attempts if p!=16],
                restores=int(row[5]),forwards=int(row[7]),
                scoring=["qwen" if mask&(1<<i) else "overlap" for i in range(2)])
    if big:
        result["model"]="Qwen3-8B"
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("clues",nargs=2)
    cli.add_argument("--item",nargs=3,action="append",required=True,metavar=("NAME","COST","DESCRIPTION"))
    cli.add_argument("--cap",type=int,required=True,help="combined price ceiling")
    cli.add_argument("--forwards",type=int,default=128,help="model step allowance (0 to 128)")
    cli.add_argument("--policy",choices=["auto","symbolic","neural"],default="auto")
    cli.add_argument("--abstain",choices=["never","price","evidence"],default="never",
                     help="reject substitutions or additionally require unambiguous descriptor support")
    cli.add_argument("--model",choices=["0.6b","8b"],default="0.6b",
                     help="8b uses the original-checkpoint deployment from make vm-8b")
    cli.add_argument("--device",choices=["cpu","gpu","check"],default="gpu")
    try:
        print(json.dumps(solve(cli.parse_args())))
    except (OSError, ValueError) as exc:
        cli.error(str(exc))


if __name__=="__main__":
    main()
