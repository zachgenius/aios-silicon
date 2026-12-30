"""E353. Charge all proposal, rejected, recovery and scalar tail work."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify_check import ROOT,EXE,DISABLED,check,run
from verify_time import report


def main():
    check(sys.flags.no_site and sys.flags.isolated,"isolated Python")
    data = (ROOT/"fresh.json").read_bytes()
    spec = json.loads(data)
    check(spec["host"]==sha256(EXE.read_bytes()).hexdigest() and len(spec["cases"])==6,"panel")
    print("host",spec["host"],"panel",sha256(data).hexdigest(),"serial first/full, causal first/full")
    orders = [[(rep+i)%4 for i in (0,1,3,2)] for rep in range(4)]
    for c in spec["cases"]:
        # The process receives only prompt IDs, output limit, EOS and
        # mode. Golden IDs and digests are used after the worker exits.
        panel = [(c["ids"],k,DISABLED,m) for m in (None,"suffix") for k in (1,33)]
        rows = panel+[panel[j] for order in orders for j in order]
        results = run(rows)
        for r,(_,k,_,_) in zip(results,rows,strict=True):
            check(r[1]==c["gold"][:k] and r[0]==c["digests"][int(k>1)],"changed ID or digest")
        path = results[3][2]
        commits = [int(v) for v in path if v!="s"]
        tail = path.count("s")
        check(sum(commits)+tail==32,"feedback count")
        print("case",c["name"],"prompt",len(c["ids"]),"path",path,
              "mean committed",round(sum(commits)/len(commits),4),"tail",tail,
              "discarded",4*len(commits)-sum(commits))
        it = iter(results[4:])
        times = []
        for order in orders:
            r = {j:next(it) for j in order}
            check(path==r[3][2],"unstable path")
            times.append([r[j][3:] for j in range(4)])
            print("order",order,"GPU and wall ms",times[-1])
        for idx,label in enumerate(("GPU","wall")):
            t = [[pair[idx] for pair in trial] for trial in times]
            check(all(x[1]>x[0] and x[3]>x[2] for x in t),"unstable timing")
            print(label,"full medians ms",median(x[1] for x in t),median(x[3] for x in t))
            report("feedback ratio",[(x[1]-x[0])/(x[3]-x[2]) for x in t])
            report("full ratio",[x[1]/x[3] for x in t])
    print("PASS 96 timed requests, 24 warmups excluded, every offer, digest and output verified")


if __name__=="__main__":
    main()
