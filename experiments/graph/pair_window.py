"""Paired warm latency and score checks on two window images."""
from contextlib import ExitStack
from statistics import median
from pathlib import Path
import hashlib
import subprocess
import sys
import numpy as np
from perf_window import idle_required
from test_window import prompt,record,check,invoke


def compare(left,right):
    idle_required()
    data=record(prompt(4096),12)
    print("request",hashlib.sha256(data).hexdigest())
    expected=[21718,13,576,6722,315,9625,374,12095,13,576,6722,315]
    for root in (left,right):
        print(root,hashlib.sha256((root/"window").read_bytes()).hexdigest())
    def scores(root):
        rows=np.frombuffer(invoke(root,"scores",data),"<f4").reshape(12,-1)
        check(rows.argmax(1).tolist()==expected and np.isfinite(rows).all(),"score check")
        return rows
    a,b=scores(left),scores(right)
    error=np.linalg.norm(a-b,axis=1)/np.linalg.norm(a,axis=1)
    print("full vocabulary",a.shape,"relative L2",error.tolist(),"bit equal",np.array_equal(a,b))
    check(error.max()<1e-4,"vocabulary mismatch")
    with ExitStack() as ctx:
        jobs={k:ctx.enter_context(subprocess.Popen([k/"window","generate"],stdin=subprocess.PIPE,
                                                   stdout=subprocess.PIPE)) for k in (left,right)}
        times={k:[] for k in jobs}
        for j in range(-1,6):
            idle_required()
            for k in list(jobs)[::1 if j%2==0 else -1]:
                p=jobs[k]
                p.stdin.write(data)
                p.stdin.flush()
                col=p.stdout.readline().split()
                check(list(map(int,col[:2]))==[4096,12] and list(map(int,col[7:]))==expected,"reply")
                a,b=map(float,col[3:5])
                print("trial",j,k,"submissions",int(col[2]),"first",a,"request",b)
                if j>=0:
                    times[k].append([a,b-a,b])
        for p in jobs.values():
            p.stdin.close()
            check(p.wait(timeout=30)==0,"engine")
        for k,rows in times.items():
            print(k,"median first/decode/request",list(map(median,zip(*rows))))
        for i in range(3):
            ratios=[a[i]/b[i] for a,b in zip(times[left],times[right],strict=True)]
            print(("first","decode","request")[i],"paired speedup",median(ratios),
                  "candidate wins",sum(x>1 for x in ratios))
    print("PASS alternating 6 pairs after warmup, all generated IDs and 12 full score rows")


if __name__=="__main__":
    compare(Path(sys.argv[1]),Path(sys.argv[2]))
