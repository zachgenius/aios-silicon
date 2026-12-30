"""E365. Price exact paired projections and recovery on identical feedback paths."""
from hashlib import sha256
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from duo_cost_check import (EXE,SERIAL,STOCK,CAPTURE,CHECK,MATRICES,CACHED,
                            case,check,references,run)
from verify_time import report


def measure(seq,kind,wrong,groups,tail):
    target = case(seq,6,17,wrong)
    panel = [(SERIAL,case(seq,6,1)),(SERIAL,target),(STOCK,case(seq,6,1+tail)),
             (STOCK,target),(MATRICES,target),(CACHED,target)]
    orders = [[(r+i)%6 for i in (0,1,-1,2,-2,3)] for r in range(6)]
    check(len({x for order in orders for x in zip(order,order[1:])})==30,"carryover")
    rows = [(CAPTURE,target),(CHECK,target)]+panel+[panel[j] for order in orders for j in order]
    answers = run(rows)
    for (mode,(_,k,_,_)),r in zip(rows,answers,strict=True):
        ref = answers[1 if k==17 else 4 if k==2 else 2]
        check(r[:2]==ref[:2] and r[1]==seq[6:6+k],"request digest")
        if k==17 and mode!=SERIAL:
            check(r[2]==answers[0][2] and r[2].count("s")==tail and len(r[2])==groups+tail,"path")
    check(answers[0][:2]==answers[3][:2],"serial control")
    print(kind,"prefix",seq[:6],"path",answers[0][2],"digest",answers[0][0])
    it = iter(answers[8:])
    trials = []
    for order in orders:
        trial = {j:next(it)[3:] for j in order}
        times = [trial[j] for j in range(6)]
        print("order",order,"GPU and wall by mode",times)
        a,b,c,d,e,f = (v[0] for v in times)
        trials.append(((b-a)/16,(d-c)/groups,(e-c)/groups,(f-c)/groups))
    return trials


def main():
    check(sys.flags.no_site and sys.flags.isolated,"use isolated Python")
    print("probe",sha256(EXE.read_bytes()).hexdigest())
    print("modes serial first/full, stock first+tail/full, matrices full, cached full")
    patterns = [("hits",(),8,0),("mixed",range(1,17,3),10,1),("misses",range(1,17),15,1)]
    trials = {label:[] for label,*_ in patterns}
    for i,seq in enumerate(references()):
        for pattern in patterns[::1 if i==0 else -1]:
            trials[pattern[0]] += measure(seq,*pattern)
    for name,t in trials.items():
        print(name,len(t),"balanced trials")
        for label,v in zip(("serial/row","stock/pair","matrices/pair","cached/pair"),zip(*t)):
            report(label+" GPU ms",v)
        report("stock minus matrices ms/pair",[b-c for a,b,c,d in t])
        report("matrices minus cached ms/pair",[c-d for a,b,c,d in t])
        report("matrices/serial ratio",[c/a for a,b,c,d in t if a>0])
    check(all(t[0]>0 for v in trials.values() for t in v),"invalid serial timing")
    # E363 paths and E358 predictor proxy. Show current and earlier fixed
    # rates separately. Do not interpret the synthetic paths as inference.
    for label,h,m,tail in [("previous",103,44,6),("fresh",87,15,3)]:
        n = 2*h+m+tail
        print(label,"hits",h,"misses",m,"tail",tail)
        for scenario,s in [("concurrent controls",median(t[0] for v in trials.values() for t in v)),
                           ("E362 normalized",8.79158)]:
            budget = (n/2-tail)*s/(h+m)
            print(scenario,"serial",s,"2x budget ms/pair",budget,"after 1.980 ms",budget-1.980)
            for j,title in [(1,"stock"),(2,"matrices"),(3,"cached")]:
                cost = sum(count*median(t[j] if scenario=="concurrent controls" else t[j]*s/t[0] for t in trials[k])
                           for count,k in ((h,"hits"),(m,"misses")))
                per = cost/(h+m)
                print(title,"ms/pair",round(per,5),"2x slack after proxy",round(budget-per-1.980,5),
                      "modeled free and charged feedback ratios",
                      *(round(n*s/(cost+tail*s+(h+m)*p),5) for p in (0,1.980)))
    print("PASS 216 timed requests, 36 warmups and 12 recording/check requests excluded")


if __name__=="__main__":
    main()
