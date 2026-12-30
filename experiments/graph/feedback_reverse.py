"""E349. Run every matrix on its recorded inputs, replaying state writes."""
from hashlib import sha256
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from feedback_validate import (IMAGE,PLAN,STOCK,RECORD,CACHED,reject,row,references,audit,check)
from feedback_time import FIRST,report

RECORD_X,LINEAR,CHECK_X,MINIMAL_X = range(9,13)


def main():
    check(sys.flags.no_site and sys.flags.isolated,"use isolated Python")
    print("control",sha256((PLAN/"audit").read_bytes()).hexdigest(),"probe",sha256((IMAGE/"audit").read_bytes()).hexdigest())
    seqs = references()
    keys = [FIRST,STOCK,LINEAR,MINIMAL_X]
    lengths = [1,2,9,16,17]
    controls = []
    for seq in seqs:
        ctrl = audit([row(1,seq,k) for k in lengths])
        gold = {k:r[:2] for k,r in zip(lengths,ctrl,strict=True)}
        controls.append(gold)
        tests = [row(RECORD_X,seq),row(CHECK_X,seq)]+[
            row(m,seq,k) for k in lengths for m in keys[1:]]
        for r,(_,_,k,_,_) in zip(audit(tests,IMAGE),tests,strict=True):
            check(r[:2]==gold[k] and r[1]==seq[6:6+k],"state, logits or ID mismatch")
        print("verified all projection outputs during 16 feedback steps",seq[:6],"final digest",gold[17][0])
    a,b = seqs
    for tests in [[row(RECORD_X,a),row(LINEAR,b)],[row(RECORD,a),row(LINEAR,a)],
                  [row(RECORD_X,b),row(CACHED,b)],[row(RECORD_X,a,2),row(LINEAR,a)]]:
        reject(tests,"uncaptured trajectory")
    reject([row(RECORD_X,b),row(CHECK_X,b,9)],"full check required")
    print("PASS all 5984 projection outputs, 30 boundary comparisons, five capture guards")
    print("GPU ms labels",dict(zip(keys,["first","stock","projections and copies","same plus 1811 minimal"])))
    times = []
    for seq,gold in zip(seqs,controls,strict=True):
        def trial(key):
            return row(STOCK,seq,1) if key==FIRST else row(key,seq)
        orders = [[keys[(rep+j)%4] for j in (0,1,3,2)] for rep in range(4)]
        rows = [row(RECORD_X,seq),row(CHECK_X,seq)]+[trial(m) for m in keys]
        rows += [trial(m) for order in orders for m in order]
        answers = audit(rows,IMAGE)
        for r,(_,_,k,_,_) in zip(answers,rows,strict=True):
            check(r[:2]==gold[k] and r[2]>0,"timed result")
        it = iter(answers[6:])
        for order in orders:
            times.append({m:next(it)[2] for m in order})
            print("order",order,"GPU ms",times[-1])
    for a,b,title in [(STOCK,FIRST,"stock"),(LINEAR,FIRST,"projections and copies"),
                      (STOCK,LINEAR,"paired saving"),(MINIMAL_X,LINEAR,"1811 extra minimal")]:
        report(title+" GPU ms/step",[(r[a]-r[b])/16 for r in times])
    report("paired speed ratio",[(r[STOCK]-r[FIRST])/(r[LINEAR]-r[FIRST]) for r in times])
    print("PASS 32 timed requests, captures, projection checks and warmups excluded")


if __name__=="__main__":
    main()
