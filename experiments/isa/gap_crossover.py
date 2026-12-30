"""Diagnostic only. Change only the single-row attention crossover."""
from contextlib import ExitStack
from statistics import median
import subprocess
import numpy as np
from gap_graph import ROOT,env,prompt,record,check,digest,idle_required


def main():
    idle_required()
    engines=[ROOT/"window",ROOT/"early"]
    for path in engines:print(path.name,digest(path.read_bytes()))
    settings=env("native")
    data=b"".join(record(prompt(n),8) for n in (256,512))
    rows=[]
    for path in engines:
        scores=subprocess.check_output([path,"scores"],input=data,env=settings,timeout=60)
        rows.append(np.frombuffer(scores,"<f4").reshape(2,8,151936))
    ref,alt=rows
    check(np.isfinite(rows).all() and ref[1].tobytes()==alt[1].tobytes(),"512 negative control")
    for n,a,b in zip((256,512),ref,alt):
        err=np.linalg.norm(a-b,axis=1)/np.linalg.norm(a,axis=1)
        print(n,"relative L2",float(err.max()),"bit equal",a.tobytes()==b.tobytes())
        check(err.max()<1e-4 and np.array_equal(a.argmax(1),b.argmax(1)),"score disagreement")
    with ExitStack() as stack:
        jobs={p.name:stack.enter_context(subprocess.Popen([p,"generate"],stdin=subprocess.PIPE,
              stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=settings)) for p in engines}
        for n in (512,256):
            data=record(prompt(n),64)
            print(n,"payload",digest(data))
            ids=None
            times={key:[] for key in jobs}
            for j in range(-1,6):
                idle_required()
                for key in list(jobs)[::1 if j%2==0 else -1]:
                    p=jobs[key]
                    p.stdin.write(data)
                    p.stdin.flush()
                    f=p.stdout.readline().split()
                    check(list(map(int,f[:3]))==[n,64,n//256+1] and len(f)==71,"reply")
                    if ids is None:
                        ids=f[7:]
                        print(n,"IDs",list(map(int,ids)))
                    check(f[7:]==ids,"divergent history")
                    a,b,g,h=map(float,f[3:7])
                    check(0<g<h<=b and g<=a<b,"timing")
                    print(n,j,key,"decode wall/gpu ms",b-a,h-g)
                    if j>=0:times[key].append(b-a)
            for key,t in times.items():
                print(n,key,"median decode t/s",median(63000/x for x in t))
            ratios=[a/b for a,b in zip(times["window"],times["early"],strict=True)]
            print(n,"paired decode ratio",median(ratios),"wins",sum(r>1 for r in ratios))
        for p in jobs.values():
            p.stdin.close()
            check(p.wait(timeout=30)==0 and b"Apple M3 Max" in p.stderr.read(),"worker")
    idle_required()
    print("PASS single-row crossover and unchanged 512 control, complete IDs and submission counts")


if __name__=="__main__":
    main()
