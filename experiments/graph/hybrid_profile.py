"""E338. Repeat disjoint sets of pure dispatches. Check both banks and final logits."""
from hashlib import sha256
from pathlib import Path
from statistics import median
import json
import struct
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from hybrid_replay import CASES, ROOT, check, link, packet

PLAN = Path(Path("build/capture/hybrid-planned").read_text().strip()).resolve()
LABELS = ["full","prompt","output projection","other projections","local state","remaining","minimal"]


def audit(rows,root=PLAN):
    data = bytearray()
    for mode,ids,limit,interval,eos in rows:
        raw = packet(ids,limit,interval,eos)
        data.extend(raw[:16]+struct.pack("<I",mode)+raw[16:])
    p = subprocess.run([root/"audit"],input=data,capture_output=True,cwd="/",timeout=180)
    print(p.stderr.decode().strip())
    check(p.returncode==0,"audit worker")
    results = []
    for line,(_,ids,limit,interval,eos) in zip(p.stdout.decode().splitlines(),rows,strict=True):
        digest,n,pos,ms,gpu,*tokens = line.split()
        out = list(map(int,tokens))
        steps = len(ids)+len(out)-1
        check(0<len(out)<=limit and (len(out)==limit or out[-1]==eos) and eos not in out[:-1],"EOS")
        check(int(pos)==steps and int(n)==(steps+interval-1)//interval and len(digest)==64,"cursors")
        results.append((digest,out,float(gpu)))
    return results


def main():
    check(sys.flags.no_site and sys.flags.isolated,"use python3 -I -S")
    a,b = [json.loads((r/"manifest.json").read_text()) for r in (ROOT,PLAN)]
    check(all(a[k]==b[k] for k in a.keys()|b.keys() if k not in ("archives","controls")),"layout")
    libraries = [f"op{i}.metallib" for i in range(len(a["archives"]))]+[k+".metallib" for k in a["controls"]]
    for f in ["graph.inc","resident.inc",*libraries]:
        check((PLAN/f).read_bytes()==(ROOT/f).read_bytes(),"control differs "+f)
    print("identical E336 graph, bindings and Metal libraries","plan",sha256((PLAN/"schedule.inc").read_bytes()).hexdigest())
    link(PLAN,scheduled=True,audit=True)
    modes = [0,2,3,4,5,6,1]
    rows = [(m,CASES[0][0],8,64,248044) for m in modes]
    orders = []
    for rep in range(8):
        ids,gold = CASES[rep%2]
        offset = rep%len(modes)
        order = modes[offset:]+modes[:offset]
        if (rep//2)%2:
            order.reverse()
        orders.append(order)
        rows.extend((m,ids,len(gold),64,248044) for m in order)
    results = iter(audit(rows))
    warm = [next(results) for m in modes]
    check(all(x[:2]==warm[0][:2] and x[1]==CASES[0][1] for x in warm),"warmup changed bytes")
    times = []
    for rep,order in enumerate(orders):
        group = {m:next(results) for m in order}
        check(all(x[:2]==group[0][:2] and x[1]==CASES[rep%2][1] for x in group.values()),
              "repeated work changed bytes")
        times.append([group[i][2] for i in range(len(modes))])
        print("rep",rep,"order",order,"sha256",group[0][0],"GPU ms in mode order",*times[-1])
    print("baseline GPU ms per 12-position request incl state copy",median(x[0] for x in times))
    for j,label in enumerate(LABELS[1:],1):
        count = 4 if j==1 else 12
        paired = [(x[j]-x[0])/count for x in times]
        print(label,"paired GPU delta per affected position ms",median(paired),"range",min(paired),max(paired))
    print("PASS all 63 requests, final logits and both private banks identical within each comparison")


if __name__=="__main__":
    main()
