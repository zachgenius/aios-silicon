"""E366. Measure native draft-head cost and price verified routes separately."""
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from draft_test import ALL,MODES,PRIMARY,check,load,path,run
from verify_time import report

# E365 matched serial, full pair hit/miss and projection diagnostic hit/miss, ms.
SERIAL = 8.64394140625
FULL = (10.09317,10.27328)
REPLAY = (5.61603,5.62582)
# E358 depth-one minus embedding-only. Sensitivity, not measured MTP work.
CORE = 1.980-1.608


def time_heads(cases):
    check(ALL==6,"orders require six modes")
    orders = [[(i+j)%ALL for j in (0,1,-1,2,-2,3)] for i in range(ALL)]
    check(len({ab for row in orders for ab in zip(row,row[1:])})==30,"carryover")
    costs = [[] for _ in MODES]
    # A command contains 32 separate matvec/selection pairs. No weight
    # reuse across positions within a dispatch. Warm caches remain possible.
    for c in cases:
        rows = [(c,m) for m in range(ALL)]+[(c,m) for order in orders for m in order]
        it = iter(run(rows)[ALL:])
        for order in orders:
            trial = {m:next(it) for m in order}
            print(c["name"],"order",order,"GPU ms per selection in mode order",
                  [round(trial[m],7) for m in range(ALL)])
            for m in range(ALL):
                costs[m].append(trial[m])
    for mode,v in zip(MODES,costs,strict=True):
        report("head ms "+str(mode),v)
    report("paired full/primary speed",[a/b for a,b in zip(costs[-1],costs[MODES.index(PRIMARY)],strict=True)])
    return list(map(median,costs))


def price(label,cases,m,head):
    routes = [path(c,m) for c in cases]
    text = "".join(p for p,_ in routes)
    h,r,t = map(text.count,"21s")
    g = h+r
    n = 32*len(cases)
    check(2*h+r+t==n,"route coverage")
    # All causal rows through the last visited guess. The initial prefill
    # contributes len(ids)-1 older rows and one first active predictor row.
    history = sum(v for _,v in routes)
    init = sum(len(c["ids"])-1 for c in cases)
    check(history-init>=g,"incomplete history")
    stock = h*FULL[0]+r*FULL[1]
    diag = h*REPLAY[0]+r*REPLAY[1]
    free = n*SERIAL/2-t*SERIAL-head*g
    c = free-diag
    slack = [(c-history*charge)/g for charge in (0,CORE,2*CORE)]
    with_core = t*SERIAL+head*g+history*CORE
    print(label,"mode",m,"hits attempts discarded tail",h,g,r,t,"history init and total",init,history,
          "head ms/prompt",round(head*g/len(cases),4),
          "2x room beyond diagnostic ms/pair at zero, proxy, double",*[round(v,5) for v in slack],
          "max core ms/row at diagnostic",round(c/history,5),
          "room with prefilled history",round((c-(history-init)*CORE)/g,5),
          "stock and diagnostic ratios at proxy",round(n*SERIAL/(stock+with_core),5),
          round(n*SERIAL/(diag+with_core),5),
          "fraction of E365 saving required",round((stock+with_core-n*SERIAL/2)/(stock-diag),5))


def main():
    meta = load()
    cases = meta["cases"]
    print("modes",MODES,"primary",PRIMARY,"serial",SERIAL,"full",FULL,"diagnostic",REPLAY,"core proxy",CORE)
    held = [c for c in cases if c["panel"]=="held"]
    check(len(held)==8,"held panel")
    costs = time_heads(held)
    for name in ("frozen","fresh","held","repeat"):
        part = [c for c in cases if c["panel"]==name]
        for m,ms in enumerate(costs):
            price(name,part,m,ms)
    print("PASS 288 timed jobs of 32 independent projections each, 48 warmups excluded. "
          "Head only. Costs including verification and predictor history are modeled.")


if __name__=="__main__":
    main()
