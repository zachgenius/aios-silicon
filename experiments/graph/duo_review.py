"""E364. Price observed paths at the earlier paired control rates. No hardware run."""
import ast
from hashlib import sha256
from pathlib import Path
from statistics import median
import sys


def check(ok,message):
    if not ok:
        raise ValueError(message)


def trace(stem):
    path = Path("results")/("2026-12-25-"+stem+".txt")
    raw = path.read_bytes()
    lines = raw.decode().splitlines()
    check(lines[2]=="Clean working tree" and lines[-1]=="Suite exit=0","incomplete trace")
    print(stem,sha256(raw).hexdigest())
    return lines


def report(title,values):
    print(title,"median",round(median(values),5),"range",round(min(values),5),round(max(values),5))


def main():
    check(sys.flags.no_site and sys.flags.isolated,"use isolated Python")
    controls = trace("e362-time")
    recorded = trace("e363-offers")
    replay = trace("e364-replay")
    offers, = [s.split()[-1] for s in recorded if s.startswith("PASS ")]
    check(any(s.startswith("offers "+offers+" host ") for s in replay),"panel mismatch")
    costs = []
    mixed = []
    for line in controls:
        if " GPU and wall ms by mode " not in line:
            continue
        values = ast.literal_eval(line.split(" by mode ")[1])
        a,b,c,d,e,f = [gpu for gpu,wall in values]
        serial = (b-a)/16
        hit = (d-c)/8
        # Fifteen failed guesses, then one scalar step.
        miss = (f-c-serial)/15
        check(min(serial,hit,miss)>0,"invalid controls")
        costs.append((serial,hit,miss))
        mixed.append((5*hit+5*miss+serial)/(e-c)-1)
    check(len(costs)==12,"control trial count")
    report("serial ms",[s for s,h,m in costs])
    report("hit ms",[h for s,h,m in costs])
    report("miss ms",[m for s,h,m in costs])
    report("mixed signed relative error",mixed)
    routes = {line.split()[0]:line.split()[-1] for line in replay if " target digest " in line}
    check(len(routes)==16,"trajectory count")
    for label,n in (("frozen",8),("fresh",6),("repeat",2)):
        part = [line.split()[1] for line in recorded if line.startswith(label+" ") and " prompt " in line]
        check(len(part)==n,"panel size")
        route = "".join(routes[name] for name in part)
        hits,misses,tails = map(route.count,"21s")
        check(2*hits+misses+tails==32*n,"feedback length")
        groups = hits+misses
        print(label,"hits misses tails",hits,misses,tails)
        trials = [(32*n*s,hits*h+misses*m+tails*s) for s,h,m in costs]
        for charge in (0,1.608,1.980):
            report("modeled feedback ratio at "+str(charge)+" ms/group",
                   [a/(b+groups*charge) for a,b in trials])
        report("2x combined ms per pair after tails",[(16*n-tails)*s/groups for s,h,m in costs])
        for target in (1,2):
            report("modeled allowance ms/group at "+str(target)+"x",
                   [(a/target-b)/groups for a,b in trials])
        live = [ast.literal_eval(line.split(" mode order ")[1]) for line in replay
                if " GPU and wall in mode order " in line and line.split()[0] in part]
        check(len(live)==4*n,"live trials")
        report("live serial ms/row",[(b[0]-a[0])/32 for a,b,c,d in live])
    print("PASS re-priced 16 verified paths with 12 measured control sets. Estimates only.")


if __name__=="__main__":
    main()
