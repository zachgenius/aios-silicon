"""E358. Measure native autonomous truncated passes, including full vocabulary."""
from hashlib import sha256
from pathlib import Path
from statistics import median
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lens_validate import ROOT,EXE,FULL,FREE,check,run
# E352 marginal GPU medians in nanoseconds.
SERIAL,FOUR = 8588650,13842050


def main():
    check(sys.flags.isolated and sys.flags.no_site,"isolated Python")
    raw = (ROOT/"panel.json").read_bytes()
    panel = json.loads(raw)
    check(panel["host"]==sha256(EXE.read_bytes()).hexdigest(),"host changed")
    print("host",panel["host"],"panel",sha256(raw).hexdigest())
    depths = [0,1,4,FULL//2,FULL-4,FULL-1,FULL]
    samples = {d:[] for d in depths}
    for idx,c in enumerate(panel["cases"][:2]):
        x = c["ids"]
        n = len(x)
        requests = [(FREE,d,n,13,x) for d in depths]
        for rep in range(4):
            order = depths[rep:]+depths[:rep]
            if (rep+idx)%2:
                order.reverse()
            for d in order:
                for k in ((1,13) if (rep+idx)%2==0 else (13,1)):
                    requests.append((FREE,d,n,k,x))
        answers = run(requests)
        expected = {d:r[0][0] for d,r in zip(depths,answers[:len(depths)],strict=True)}
        for d in depths:
            check(expected[d][0]==c["layers"][d][0],"first choice")
        check(expected[FULL]==c["goal"][:13],"target trajectory")
        for i in range(len(depths),len(requests),2):
            a,b = requests[i:i+2]
            d = a[1]
            check(b[1]==d and {a[3],b[3]}=={1,13},"timing pair")
            pair = {}
            for req,(out,gpu,ms) in zip((a,b),answers[i:i+2],strict=True):
                k = req[3]
                check(out[0]==expected[d][:k],"output drift")
                pair[k] = (gpu,ms)
            gpu,wall = [(pair[13][j]-pair[1][j])/12 for j in (0,1)]
            samples[d].append((gpu,wall))
            print(c["name"],"depth",d,"first k",a[3],"GPU/wall ms",pair)
    allowance = (2*SERIAL-FOUR)/1e6
    print("E352 ms available for three proposals at perfect acceptance",allowance)
    for d,rows in samples.items():
        gpu,wall = zip(*rows)
        cost = median(gpu)
        print("depth",d,"median marginal GPU ms",round(cost,5),"range",round(min(gpu),5),round(max(gpu),5),
              "wall",round(median(wall),5),"three proposals",round(3*cost,5),
              "perfect acceptance modeled ratio",round(4*SERIAL/(FOUR+3e6*cost),4))
    print("PASS 112 timed requests plus 14 warmups, paired tokens, reset and first selection")


if __name__=="__main__":
    main()
