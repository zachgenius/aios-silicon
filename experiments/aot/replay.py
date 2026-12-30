"""Re-lower verified local deployments without rewriting any weight segment."""
import copy
import hashlib
import json
from pathlib import Path
import sys

from graph import CONFIG, BIG, require
from lower import lower,header
from score import derive


def compile_plan(root,split):
    g=json.loads((root/"graph.json").read_bytes())
    require(g["spec"]==(BIG if root.name=="8b" else CONFIG),"wrong deployment")
    plan=lower(g,split)
    text=header(plan)
    require(header(json.loads(json.dumps(plan,sort_keys=True)))==text,"unstable schedule serialization")
    faults=("prefix","head","score","commit","range","coverage","limit","cache",*plan["profile"])
    for fault in faults:
        bad=copy.deepcopy(plan)
        if fault in ("prefix","head","score","commit"):
            bad[fault]-=1
        elif fault in bad["profile"]:
            bad["profile"][fault]=0
        elif fault=="range":
            bad["commands"][-1]["constants"][0]+=1
        elif fault=="coverage":
            bad["commands"][plan["score"]-1]["args"][2][1]+=4
        elif fault=="limit":
            bad["limits"]["outputs"]=65
        else:
            bad["cache"]["bytes"]-=4
        try:
            header(bad)
        except ValueError:
            continue
        raise AssertionError(fault)
    suffix="_split" if split else ""
    if g["spec"]==BIG:
        (root/f"score{suffix}.hpp").write_text(derive(g,plan))
    (root/f"plan{suffix}.json").write_text(json.dumps(plan,sort_keys=True,indent=2)+"\n")
    (root/f"schedule{suffix}.hpp").write_text(text)
    print(root.name,g["source"],"split",split,"prefix",plan["prefix"],"score",plan["score"],
          "decode",len(plan["commands"]),"schedule",hashlib.sha256(text.encode()).hexdigest())
    return plan,len(faults)


if __name__=="__main__":
    for name in sys.argv[1:] or ["qwen","8b"]:
        require(name in ("qwen","8b"),"unknown profile")
        root=Path("build/aot")/name
        normal,tests=compile_plan(root,False)
        alternate,extra=compile_plan(root,True)
        require(alternate["prefix"]==normal["prefix"]+1 and
                alternate["score"]==normal["score"]+2 and
                alternate["commit"]==normal["commit"]+2,"split not exercised")
        print("PASS",name,"two schedules, rejected",tests+extra,"invalid variants")
