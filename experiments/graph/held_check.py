"""E393. Verify the E392 workers and eight held trajectories before measuring."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from phase_check import audit,check,digest,image
from resident_latency import prepare,pool

ENGINES=("base","queue","llama")
HASHES={
    "dump":"643398f92c3cf1c8f3d8ec95d11ce0b09e20970e35a3ad4b004bfc361c43ab1e",
    "hold_phase_audit":"fe8505e9b78b60f4bcbb5332a282cbfe70d2bc5861c62c349bc72c0e547a52d3",
    "hold_generate":"538054319edc50601350fc931a05342c4c46ae57aac4cc671ae47e4fb1296997",
}


def panel_data():
    root=image("narrow")
    for key,h in HASHES.items():
        check(digest(root/key)==h,"E392 binary changed "+key)
    panel=prepare(external=True)
    for i,(name,ids,gold) in enumerate(panel["held"]):
        check(0<len(ids)<=32 and len(gold)==33,"held lengths")
        print("held",i,name,len(ids),len(gold))
    return panel


def worker(panel,engine):
    check(engine in ENGINES,"engine")
    if engine=="queue":return pool(panel,["base"],hold="queue")
    return pool(panel,[engine])


def request(issue,panel,i):
    return issue(0,i,len(panel["held"][i][1]),33,held=True)


if __name__=="__main__":
    panel=panel_data()
    rows=[]
    for name,ids,gold in panel["held"]:
        rows.append((ids,33,0xffffffff,gold))
        stop=gold[2]
        rows.append((ids,33,stop,gold[:gold.index(stop)+1]))
        if 248044 in gold:
            rows.append((ids,33,248044,gold[:gold.index(248044)+1]))
    rows.append(rows[0])
    print("verified lengths requested",[len(x[-1]) for x in rows])
    ref=audit("narrow","base",rows)
    check(audit("narrow","timeline",rows,hold="queue")==ref,"state or logits")
    for engine in ENGINES:
        with worker(panel,engine) as issue:
            for i in range(8):request(issue,panel,i)
    print("PASS both banks, final scores, isolation, EOS, three engines, greedy IDs")
