"""E324. Audit the exact recorded workload and screen the six paired rounds."""
from pathlib import Path
from statistics import mean,median
import sys
from layer_plan import check,baseline,digest,read,show
from layer_replay import samples,MODES
from continuation_review import identity

PLAN = Path("results/2026-12-25-e322-plan.txt")
TRACE = Path("results/2026-12-25-e323-replay.txt")


def audit(rows):
    identity(rows)
    check([p[1:] for p in rows if p[0]=="order"]==[
        ["tile","1757","ac50d82aa30d1e0ec4f1b9efbe55e226fc1c6dec4be40bf7d007ea87d00fd0d6"],
        ["layer","1757","d76d2b81a7606c3036f5145ff90150989e741f83d133cf44bcfaeca3af8b5230"],
        ["product","1757","9d61c6ee6d325ea7d7c9a6d092b5952b86b4d0db42a80675f67c6a3d868f404f"]],"schedule")
    check([p[3] for p in rows if p[0]=="probe"]==
          ["7b3b84f6578babcfb524e431ecd624dc88784c158179c43e4f912c16f74e09f5"],"wire")
    check([p[2:] for p in rows if p[0]=="snapshot"]==
          [["5505024000","6429868032","total","buffers","14149231144"]],"bounds")
    check([p[1] for p in rows if p[0]=="reference"]==
          ["d847935f9bf456c1d242bf8092f98ef43819f9e09fd3460a1d18d81c1fde36d6"],"snapshot digest")
    return samples(rows)


def review(path=TRACE):
    if path==TRACE:
        check(digest(PLAN.read_bytes())=="0f66601de7cacd16c669014f4ef3d153b7d2805c2ce6820954fc5419d0d64d33" and
              digest(path.read_bytes())=="db60dc2903548e593a98e2a7980fbe9d4cb9659361eaecfa80ae3cb92ce4267c","evidence")
        read(PLAN)
    data = audit(read(path))
    feedback,wall,target = baseline()
    def series(m,p):
        return [data[r,m,p] for r in range(6)]
    base = series(0,0)
    totals = []
    for name,(m,p) in zip(("tile","layer","product","projections","attention"),MODES,strict=True):
        xs = series(m,p)
        show(name,"GPU ms mean median min max",mean(xs),median(xs),min(xs),max(xs),
             "samples within target",sum(x<=target for x in xs))
        if p==0:
            ratios = [a/b for a,b in zip(base,xs)]
            totals.extend(xs)
            show(name,"paired median speed ratio",median(ratios),"wins",sum(x>1 for x in ratios),
                 "estimated E319 ratio if all other prompt work free",wall/(feedback+mean(xs)))
    best = min(totals)
    show("fastest combined vs target ms",best,target,"factor still needed",best/target,
         "ratio with only E319 feedback added",wall/(feedback+best))
    for p,flop in ((1,3525094408192),(2,1871987081216)):
        show("phase",p,"useful TFLOP/s mean-time equivalent",flop/mean(series(2,p))/1e9,
             "required even if given entire prefill budget",flop/target/1e9)
    show("ideal overlap of fastest separate samples ms",max(min(series(2,p)) for p in (1,2)))
    print("PASS workload, reference digests, paired order, timings and state")


if __name__=="__main__":
    review(*map(Path,sys.argv[1:]))
