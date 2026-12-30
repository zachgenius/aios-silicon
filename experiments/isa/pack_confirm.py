"""Confirm the 4K prompt effect separately from decode and the external engine."""
from contextlib import ExitStack
from statistics import median
import math
import subprocess
from causal_block import ROOT,env,prompt,record
from probes import folder,digest,check
from perf_window import idle_required


def main():
    idle_required()
    data=record(prompt(4096),1)
    print("workload",digest(data))
    images={"native":ROOT,"shared":folder("shared")}
    rows={key:[] for key in images}
    with ExitStack() as ctx:
        jobs={}
        for name,path in images.items():
            print("binary",name,digest((path/"window").read_bytes()))
            jobs[name]=ctx.enter_context(subprocess.Popen([path/"window","generate"],env=env("native"),
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE))
        for j in range(-2,16):
            idle_required()
            for key in list(jobs)[::1 if j%2==0 else -1]:
                p=jobs[key]
                p.stdin.write(data)
                p.stdin.flush()
                f=p.stdout.readline().split()
                check(list(map(int,f[:3]))==[4096,1,16] and f[7:]==[b"21718"],"reply")
                wall,gpu=map(float,(f[3],f[5]))
                check(0<gpu<=wall and math.isfinite(wall),"timing")
                print("prefill",j,key,wall,gpu)
                if j>=0:rows[key].append((wall,gpu))
        for name,p in jobs.items():
            p.stdin.close()
            check(p.wait(timeout=30)==0,"engine exit")
            log=p.stderr.read()
            check(b"Apple M3 Max" in log and b"policy=native" in log,"placement")
            if name=="shared":
                check(log.count(b"packing issued=1747 reused=1329")==18,"coverage")
    for i,phase in enumerate(("wall","gpu")):
        pairs=list(zip(rows["native"],rows["shared"],strict=True))
        delta=[a[i]-b[i] for a,b in pairs]
        print(phase,"native and shared medians",*[median(x[i] for x in r) for r in rows.values()])
        print(phase,"paired ms saved",median(delta),"wins",sum(x>0 for x in delta),
              "by order",median(delta[::2]),median(delta[1::2]))
    idle_required()
    print("PASS 16 pairs, two warm pairs, 16 submissions, first token and pack coverage")


if __name__=="__main__":
    main()
