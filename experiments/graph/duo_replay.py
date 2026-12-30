"""E364. Time exact pair paths with free recorded guesses, never online prediction."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify_check import DISABLED,audit,check,image,run


def measure(cases):
    # Four orders balance all 12 first-order transitions within each prompt.
    orders = [[(j+k)%4 for k in (0,1,-1,2)] for j in range(4)]
    check(len({ab for order in orders for ab in zip(order,order[1:])})==12,"carryover")
    refs = audit([(1,c["ids"],k,64,DISABLED) for c in cases for k in (1,33)])
    for i,c in enumerate(cases):
        short,long = refs[2*i:2*i+2]
        check(long[1]==c["goal"] and short[1]==long[1][:1],"independent target")
        print(c["name"],"target digest",long[0],"route",c["path"])
        panel = [(c["ids"],k,DISABLED,None if guess is None else guess[:k-1])
                 for guess in (None,c["offers"]) for k in (1,33)]
        schedule = orders[i%4:]+orders[:i%4]
        rows = panel+[panel[j] for order in schedule for j in order]
        result = run(rows,width=2)
        for r,(_,k,_,offers) in zip(result,rows,strict=True):
            ref = short if k==1 else long
            check(r[:2]==ref[:2],"state, scores or tokens "+c["name"])
            if k==33 and offers is not None:
                check(r[2]==c["path"],"visited proposals")
        it = iter(result[4:])
        c["trials"] = []
        for order in schedule:
            trial = {j:next(it)[3:] for j in order}
            c["trials"].append([trial[j] for j in range(4)])
            print(c["name"],"order",order,"GPU and wall in mode order",c["trials"][-1])


def report(name,cases):
    route = "".join(c["path"] for c in cases)
    hit,miss,tail = map(route.count,"21s")
    groups = hit+miss
    n = 32*len(cases)
    check(groups+hit+tail==n,"coverage")
    novel = []
    for c in cases:
        pos = 1
        for step in c["path"]:
            if step=="s":
                break
            if c["goal"][pos] not in c["ids"]+c["goal"][:pos]:
                novel.append(step=="2")
            pos += int(step)
        print(c["name"],"median GPU feedback ratio",
              round(median((b[0]-a[0])/(d[0]-e[0]) for a,b,e,d in c["trials"]),5))
    print(name,"unseen accepted",sum(novel),"of",len(novel),
          "seen accepted",hit-sum(novel),"of",groups-len(novel))
    print(name,"accepted",hit,"groups",groups,"discarded rows",miss,"tail",tail,
          "committed/group",(n-tail)/groups,"target rows",n+miss)
    for clock,label in enumerate(("GPU","wall")):
        # Sum durations across prompts within each repeat before taking ratios.
        totals = [[sum(c["trials"][r][j][clock] for c in cases) for j in range(4)] for r in range(4)]
        for phase in ("request","feedback"):
            pairs = [(serial,replay) if phase=="request" else (serial-first,replay-base)
                     for first,serial,base,replay in totals]
            check(all(min(x)>0 for x in pairs),"durations")
            ratios = [s/v for s,v in pairs]
            print(name,label,phase,"median serial and replay ms/prompt",
                  *(round(median(col)/len(cases),4) for col in zip(*pairs)),
                  "median ratio",round(median(ratios),5),"range",round(min(ratios),5),round(max(ratios),5),
                  "break-even and 2x ms/group",
                  *(round(median((s/f-v)/groups for s,v in pairs),5) for f in (1,2)))
            if clock==0:
                print("modeled ratio with E358 proxies 1.608 and 1.980 ms/group",
                      *(round(median(s/(v+groups*charge) for s,v in pairs),5) for charge in (1.608,1.980)))


def main():
    check(sys.flags.no_site and sys.flags.isolated,"use isolated Python")
    root = image(2)
    raw = (root/"offers.json").read_bytes()
    panel = json.loads(raw)
    cases = panel["cases"]
    check(panel["host"]==sha256((root/"audit").read_bytes()).hexdigest(),"changed verifier")
    check([c["panel"] for c in cases]==["frozen"]*8+["repeat"]*2+["fresh"]*6,"panel")
    print("offers",sha256(raw).hexdigest(),"host",panel["host"])
    print("modes 0/1 serial first/full, 2/3 replay first/full. Prediction excluded.")
    measure(cases)
    for name in ("frozen","fresh","repeat"):
        report(name,[c for c in cases if c["panel"]==name])
    print("PASS 256 timed requests, 64 warmups excluded. All paths, states, scores and IDs matched.")


if __name__=="__main__":
    main()
