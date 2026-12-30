"""Balanced warm requests. Vary only the native submission interval."""
from hashlib import sha256
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from hybrid_replay import EXE, CASES, check, run


def main():
    check(sys.flags.no_site and sys.flags.isolated,"use python3 -I -S")
    print("host",sha256(EXE.read_bytes()).hexdigest())
    times = {i:[] for i in (1,4,64)}
    for rep in range(4):
        indices = [rep%2,1-rep%2]
        rows = [(CASES[0][0],8,64,248044)]
        keys = [(0,8,64)]
        for index in indices:
            order = [(n,i) for i in times for n in [1,8]]
            if (len(keys)>1)^(rep>=2):
                order.reverse()
            for n,i in order:
                rows.append((CASES[index][0],n,i,248044))
                keys.append((index,n,i))
        batch = {}
        for j,((index,n,i),(out,ms,gpu)) in enumerate(zip(keys,run(rows),strict=True)):
            check(out==CASES[index][1][:n] and ms>0 and gpu>0,"timed output or duration")
            print("warmup" if j==0 else "trial",rep,index,n,i,ms,gpu)
            if j:
                batch[index,n,i] = ms,gpu
        for index in indices:
            for i in times:
                first,_ = batch[index,1,i]
                full,gpu = batch[index,8,i]
                check(full>first,"unstable pair")
                times[i].append((first,full,gpu,full-first))
    for i,values in times.items():
        first,full,gpu,delta = map(median,zip(*values))
        samples = [v[1] for v in values]
        print("interval",i,"n",len(samples),"median ms first/full/full_gpu",first,full,gpu,
              "full range",min(samples),max(samples),"marginal tok/s",7000/delta)
    ratios = [x[1]/y[1] for x,y in zip(times[1],times[64])]
    print("paired full ratios 1/64",ratios,"median",median(ratios))
    print("PASS all 48 timed requests exact, 4 warmups excluded, reset included")


if __name__=="__main__":
    main()
