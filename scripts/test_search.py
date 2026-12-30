"""Enumerate the answer space independently and compare complete guest search records."""
import argparse
from functools import lru_cache
from itertools import product
import json
from pathlib import Path
import tempfile

from runtime_rebuild import BM, PROMPT, CAPACITY, VOCAB, reference, require
from test_cli import package, call
from check_source_capture import response
from machine_image import inspect
from search_plan import validate_plan
from session_vm import Session, command

DIGITS = json.loads((BM/"digits.json").read_text())
TEXT = [21197,1296,18638,429,216,32,28,216,33,28,216,34,30]
GOALS = [0,14,28,11] + [i for i in range(2,28,2) if i!=14] + [1,29]


def oracle(leaves, goal, tokens):
    # Count unique edges in the union of paths up to the first valid leaf.
    seen = set()
    for a,b,c in leaves:
        seen.update(((a,), (a,b), (a,b,c)))
        if 2*a+4*b+8*c==goal:
            answer = [tokens[i] for i in (a,b,c)]
            break
    else:
        answer = []
    return dict(status="verified" if answer else "unsat",ids=answer,nodes=len(seen),
                evaluations=len({p[:-1] for p in seen}),rollbacks=len(seen)-len(answer))


def review(image, control=None, *, text=None, tokenizer=None):
    info = inspect(image)
    meta = info["model"]
    prompt = TEXT if control else PROMPT
    plan = DIGITS if control else dict(DIGITS,tokens=[5,9,15])
    if text is not None:
        prompt = tokenizer.encode(text,add_special_tokens=False).ids
        tokens = tokenizer.encode("012",add_special_tokens=False).ids
        require(len(tokens)==3 and tokenizer.decode(tokens)=="012","digit oracle")
        plan = dict(DIGITS,tokens=tokens)
    require(info["search"]==plan,"changed search plan")
    tokens = plan["tokens"]
    if control:
        old = json.loads((control/"guest.json").read_text())
        require(old["files"]["data.bin"]==meta["files"]["data.bin"] and
                old["program"]==meta["program"],"different control")

    @lru_cache(None)
    def scores(prefix):
        ids = prompt + [tokens[i] for i in prefix]
        row = response(control,ids,meta["vocab"]) if control else reference(ids,1)[1]
        return tuple(float(row[t]) for t in tokens), int(row.argmax())

    leaves = list(product(range(3),repeat=3))
    ranked = sorted(leaves,key=lambda p: tuple((-scores(p[:i])[0][v],v) for i,v in enumerate(p)))
    require(scores.cache_info().currsize==13,"missing prefixes")
    cores = 4 if control else 2
    cmd = command(image,None,cores,accel="kvm" if control else "tcg",
                  cpu="host" if control else "qemu64",memory_mib=info["profile"]["memory_mib"])
    records = []
    with Session(cmd) as vm:
        vm.start(cores)
        first = vm.request(prompt,3)
        require(first["ids"][0]==scores(())[1],"generation control")
        for goal in GOALS:
            if text is None:
                got = vm.solve(prompt,goal,plan)
            else:
                got = vm.solve(text.encode(),goal,plan,text=True)
                if got["ids"]:
                    require(got.pop("text")==tokenizer.decode(got["ids"]),"decoded witness")
            want = oracle(ranked,goal,tokens)
            require(got==want,(goal,got,want))
            records.append(dict(goal=goal,lexical_nodes=oracle(leaves,goal,tokens)["nodes"],**got))
        require(any(r["ids"] and r["rollbacks"] for r in records),"no rollback")
        n = meta["capacity"]
        require(b"AIOS REJECT 1" in vm.send(f"{n} 0 14"+" 1"*n),"overflow")
        require(b"AIOS REJECT search" in vm.send(f"1 0 0 {meta['vocab']}"),"bad token")
        require(vm.solve(prompt,11,plan,cancel=True)["status"]=="cancelled","cancel")
        require(vm.solve(prompt,14,plan)==oracle(ranked,14,tokens),"search replay")
        after = vm.request(prompt,3)
        require(all(first[k]==after[k] for k in ("ids","checksum")),"isolation")
        vm.finish()
    return dict(engine=info["engine"],efi=info["efi"],weights=meta["files"]["data.bin"],
                plan=plan,prompt=prompt,records=records,independent_prefixes=13,
                replay=first["ids"],checksum=first["checksum"],cancelled=True,
                overflow_rejected=True,bad_token_rejected=True)


def synthetic(tmp):
    src = tmp/"source"
    package(src,parallel=True)
    plan = dict(DIGITS,tokens=[5,9,15])
    for bad in (dict(tokens=[5,5,15]),dict(tokens=[5,9,VOCAB]),dict(values=[0,1,True]),
                dict(max_nodes=65),dict(max_nodes=0),dict(coefficients=[1,0,1]),
                dict(coefficients=[1]*7),dict(extra=0)):
        try:
            validate_plan(dict(plan,**bad),dict(capacity=CAPACITY,vocab=VOCAB))
        except ValueError:
            continue
        raise AssertionError(bad)
    spec = tmp/"plan.json"
    spec.write_text(json.dumps(plan))
    args = ["compile",src,"--target","q35","--machine","--search-plan",spec,"-o"]
    image = tmp/"full.img"
    call(*args,image)
    result = review(image)
    spec.write_text(json.dumps(dict(plan,max_nodes=1)))
    capped = tmp/"capped.img"
    call(*args,capped)
    with Session(command(capped,None,2)) as vm:
        vm.start(2)
        limited = vm.solve(PROMPT,14,inspect(capped)["search"])
        require(limited==dict(status="limit",ids=[],nodes=1,evaluations=1,rollbacks=0),limited)
        require(vm.request(PROMPT,1)["ids"]==reference(PROMPT,1)[0],"post-limit recovery")
        vm.finish()
    return dict(result,limited=limited,rejected_plans=8)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image",type=Path)
    parser.add_argument("--control",type=Path)
    args = parser.parse_args()
    require(bool(args.image)==bool(args.control),"pass both image and Linux control")
    with tempfile.TemporaryDirectory() as tmp:
        result = review(args.image,args.control) if args.image else synthetic(Path(tmp))
    print(json.dumps(result,sort_keys=True))
