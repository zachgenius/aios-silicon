"""Review E25 paired command and stage timestamps with E22 reference IDs."""
from itertools import permutations
from math import isfinite
from statistics import median
import sys

from qwen_observe import TRUNK, HEAD, check, inspect, reference, rows

COARSE = "trunk final_norm head choice".split()
FINE = "embed rms1 qkv rotate attention out rms2 gate_up swiglu down advance norm vocab select record".split()
PROJECTIONS = "qkv out gate_up down vocab".split()


def review(lines):
    check(lines.count("E25 verified=108 full_logits=151936")==1, "missing numerical checks")
    ids = reference()["long"]
    trials = rows(lines, "step")
    check(len(trials)==108, "trial count")
    orders = list(permutations(range(3)))
    for index, context in enumerate((5,64)):
        groups = [[], [], []]
        for i,r in enumerate(trials[54*index:54*(index+1)]):
            n, slot = divmod(i,3)
            mode = orders[n%6][slot]
            check(tuple(int(r[k]) for k in ("context","round","mode","id")) ==
                  (context,n,mode,ids[context-5]), "wrong step, order or output")
            row = {k:float(r[k]) for k in ["command_us","span_us"]+COARSE+FINE}
            check(all(isfinite(v) and v>=0 for v in row.values()) and row["command_us"]>0,
                  "bad sample")
            fields = ([], COARSE, FINE)[mode]
            check(all(row[k]==0 for k in COARSE+FINE if k not in fields), "extra samples")
            row["samples"] = sum(row[k] for k in fields)
            check((mode==0)==(row["span_us"]==0) and (mode==0)==(row["samples"]==0)
                  and row["span_us"]<=1.05*row["command_us"], "bad timestamp coverage")
            groups[mode].append(row)
        control = groups[0]
        print("context",context,"ID",ids[context-5],"control logical GB/s",
              round(median((TRUNK+HEAD)/r["command_us"]/1000 for r in control),2))
        for mode,group in enumerate(groups):
            def med(key):
                return round(median(r[key] for r in group),2)
            ratio = median(r["command_us"]/c["command_us"] for r,c in zip(group,control))
            print("mode",mode,"median command, span, sum us",med("command_us"),med("span_us"),
                  med("samples"),"paired factor",round(ratio,3))
            if mode:
                print({k:med(k) for k in (COARSE if mode==1 else FINE)})
                keys = ["head"] if mode==1 else PROJECTIONS
                print("median sampled share",keys,round(100*median(
                    sum(r[k] for k in keys)/r["samples"] for r in group),2))


if __name__=="__main__":
    review(inspect(sys.argv[1]))
