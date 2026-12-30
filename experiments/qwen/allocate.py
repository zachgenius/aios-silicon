"""E31 multiple-choice knapsack over the 28 Qwen transformer blocks."""
import math
from pathlib import Path
import sys

MASKS = range(0,32,2)
BUDGET = 168
UNIT = 524288
Q4 = 372621312


def units(mask):
    if type(mask) is not int or mask not in MASKS:
        raise ValueError("invalid layer mask")
    return sum(cost for bit,cost in zip((2,4,8,16),(4,2,6,3)) if mask & bit)


def validate(masks):
    if type(masks) is not list or len(masks)!=28 or sum(map(units,masks))!=BUDGET:
        raise ValueError("expected 28 layers and exactly 460701696 bytes")


def optimize(lines):
    scores = {}
    for line in lines:
        if line.startswith("cost,"):
            _,layer,mask,value = line.split(",")
            key = int(layer),int(mask)
            if key in scores or not 0<=float(value)<math.inf:
                raise ValueError("duplicate or nonfinite cost")
            scores[key] = float(value)
    if scores.keys()!={(i,m) for i in range(28) for m in MASKS}:
        raise ValueError("incomplete costs")
    frontier = {0:(0.0,())}
    for i in range(28):
        updated = {}
        for spent,(error,path) in frontier.items():
            for mask in MASKS:
                total = spent+units(mask)
                if total<=BUDGET:
                    choice = (error+scores[i,mask],path+(mask,))
                    updated[total] = min(choice,updated.get(total,choice))
        frontier = updated
    error,policy = frontier[BUDGET]
    validate(list(policy))
    return policy,error,sum(scores[i,6] for i in range(28))


if __name__=="__main__":
    policy,score,control = optimize(Path(sys.argv[1]).read_text().splitlines())
    print(f"E31 optimum bytes={Q4+UNIT*BUDGET} score={score:.17g} e30={control:.17g}")
    print("policy,"+",".join(map(str,policy)))
