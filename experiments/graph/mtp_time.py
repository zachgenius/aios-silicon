"""E367. Native predictor timing on verified inputs, separate from target costs."""
from hashlib import sha256
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from draft_time import SERIAL,FULL as STOCK,REPLAY,CORE
from mtp_check import EXE,PRIMARY,SMALL,FULL,check,fixtures,path,route,run
from verify_time import report


def measure(c,requests,cycle,offset):
    k = len(cycle)
    orders = [[(r+i+offset)%k for i in cycle] for r in range(k)]
    check(k==len(requests) and len({ab for order in orders for ab in zip(order,order[1:])})==k*(k-1),
          "balance")
    jobs = requests+[requests[m] for order in orders for m in order]
    it = iter(run(jobs)[k:])
    trials = []
    for order in orders:
        row = {m:next(it) for m in order}
        trials.append([row[j] for j in range(k)])
        print(c["name"],order,"GPU ms by mode",trials[-1])
    return trials


def increments(cases):
    print("micro modes init without last row, first guess, body+16, 16 single, 8 double, body only")
    deltas = []
    for i,c in enumerate(cases):
        p = len(c["ids"])
        first = 1<<(p-1)
        def job(n,mask):
            return c,PRIMARY,n,mask
        requests = [job(p-1,0),job(p,first),job(p+16,0),job(p+16,first*((1<<17)-1)),
                    job(p+16,first*sum(1<<j for j in range(0,17,2))),job(p,0)]
        trials = measure(c,requests,[0,1,-1,2,-2,3],i)
        for init,start,body,ones,twos,base in trials:
            deltas.append([init/(p-1),start,(body-base)/16,(ones-start)/16,(twos-start)/8,
                           (ones-twos)/8])
        print("prompt",c["name"],"length",p,"median reset to first guess ms",median(t[1] for t in trials))
    for key,v in zip(("init per row","first guess total","body per update","one update plus head",
                      "two updates plus head","marginal readout"),zip(*deltas),strict=True):
        report("GPU ms "+key,v)


def review(label,cases):
    count = len(cases)
    n = count*32
    print(label,count,"prompts")
    for j,m in enumerate((PRIMARY,SMALL,FULL)):
        routes = [path(c,m) for c in cases]
        text = "".join(v for v,_ in routes)
        h,r,t = map(text.count,"21s")
        g = h+r
        check(n==2*h+r+t,"route")
        rows = sum(k for _,k in routes)
        stock = STOCK[0]*h+STOCK[1]*r+t*SERIAL
        diag = REPLAY[0]*h+REPLAY[1]*r+t*SERIAL
        costs = [sum(c["times"][i][j] for c in cases) for i in range(4)]
        print(label,m,"history rows",rows,"hits attempts misses tails",h,g,r,t)
        report("ms/prompt",[v/count for v in costs])
        report("ms/attempt including history",[v/g for v in costs])
        report("modeled feedback ratio stock",[n*SERIAL/(stock+v) for v in costs])
        report("modeled feedback ratio diagnostic",[n*SERIAL/(diag+v) for v in costs])
        report("ms/pair beyond diagnostic for 2x",[(n*SERIAL/2-diag-v)/g for v in costs])
        report("fraction of diagnostic saving needed",[(stock+v-n*SERIAL/2)/(stock-diag) for v in costs])
        if m==PRIMARY:
            body = [sum(c["times"][i][3] for c in cases) for i in range(4)]
            report("body ms/row",[v/rows for v in body])
            report("readout delta ms/attempt",[(v-b)/g for v,b in zip(costs,body)])
            print("E366 estimated ms/prompt",(rows*CORE+g*.43493)/count)


def main():
    cases = fixtures()["cases"]
    print("host",sha256(EXE.read_bytes()).hexdigest())
    print("E365 serial",SERIAL,"stock pair",STOCK,"diagnostic",REPLAY)
    increments([cases[i] for i in (0,2,16,21)])
    print("route modes primary, small, complete, primary without any readout")
    for i,c in enumerate(cases):
        requests = [route(c,m) for m in (PRIMARY,SMALL,FULL)]
        requests.append((*requests[0][:3],0))
        c["times"] = measure(c,requests,[0,1,-1,2],i)
    for label in ("frozen","fresh","held","repeat"):
        review(label,[c for c in cases if c["panel"]==label])
    print("PASS 144 incremental and 384 trajectory timings, 120 warmups excluded. "
          "Native predictor measured. Target costs modeled separately.")


if __name__=="__main__":
    main()
