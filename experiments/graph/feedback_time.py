"""E348. Compare substitution, read and dispatch controls on identical feedback."""
from hashlib import sha256
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from feedback_validate import (IMAGE,STOCK,RECORD,CACHED,NO_HEAD,NO_BODY,SCAN,SHAM,
                               EMPTY,MODES,row,references,audit,check)

FIRST = -1
LABELS = {FIRST:"first",STOCK:"stock",CACHED:"substitute",NO_HEAD:"skip head",NO_BODY:"skip body",
          SCAN:"substitute + read",SHAM:"substitute + 187 minimal",EMPTY:"stock + 1811 minimal"}


def report(title,values):
    print(title,"median",round(median(values),5),"range",round(min(values),5),round(max(values),5))


def main():
    check(sys.flags.no_site and sys.flags.isolated,"use isolated Python")
    print("host",sha256((IMAGE/"audit").read_bytes()).hexdigest(),"labels",LABELS)
    keys = [FIRST,*MODES]
    times,orders = [],[]
    for index,seq in enumerate(references()):
        def trial(key):
            return row(STOCK,seq,1) if key==FIRST else row(key,seq)
        rows = [row(RECORD,seq)]+[trial(m) for m in keys]
        # Balanced Latin square. Each mode occurs once in each slot, and
        # every ordered pair of distinct modes is adjacent exactly once.
        panel = []
        for rep in range(4):
            order = [keys[(2*rep+index+j)%8] for j in (0,1,-1,2,-2,3,-3,4)]
            rows.extend(trial(m) for m in order)
            panel.append(order)
        orders.extend(panel)
        answers = iter(audit(rows,IMAGE))
        capture = next(answers)
        first = next(answers)
        check(capture[1]==seq[6:23] and first[1]==seq[6:7],"warmup")
        for m in MODES:
            check(next(answers)[:2]==capture[:2],"warm mode")
        for rep,order in enumerate(panel):
            result = {m:next(answers) for m in order}
            for m,r in result.items():
                check(r[:2]==(first if m==FIRST else capture)[:2] and r[2]>0,"changed digest, tokens or clock")
            times.append({m:r[2] for m,r in result.items()})
            print("sequence",index,"rep",rep,"order",order,"GPU ms",times[-1])
    check(len(orders)==8 and all(len(set(column))==8 for column in zip(*orders)) and
          len({pair for order in orders for pair in zip(order,order[1:])})==56,"unbalanced design")
    def delta(a,b):
        return [(r[a]-r[b])/16 for r in times]
    report("first output GPU ms",[r[FIRST] for r in times])
    for m in MODES:
        report(LABELS[m]+" marginal GPU ms",[v for v in delta(m,FIRST)])
    for a,b,title in [(STOCK,CACHED,"saved all"),(STOCK,NO_HEAD,"saved head"),(STOCK,NO_BODY,"saved body"),
                      (SCAN,SHAM,"checked read vs minimal"),(SHAM,CACHED,"187 extra minimal"),
                      (EMPTY,STOCK,"1811 extra minimal")]:
        report(title+" ms/step",delta(a,b))
    report("paired stock over substitution",[(r[STOCK]-r[FIRST])/(r[CACHED]-r[FIRST]) for r in times])
    report("paired half stock ms",[x/2 for x in delta(STOCK,FIRST)])
    print("PASS 64 timed requests, 16 warmups and two captures excluded, all logits/state digests and IDs matched")


if __name__=="__main__":
    main()
