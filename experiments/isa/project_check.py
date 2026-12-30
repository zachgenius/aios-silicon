"""E173. Confirm the independent projection selection on a 4K greedy request."""
from contextlib import ExitStack
from statistics import median
import sys
import subprocess
from pathlib import Path
from project_screen import ROOT,CHOICE,IMAGE,KEY,NAMES,settings,prompt,record,check,digest,idle_required


def main():
    idle_required()
    variant=Path(ROOT.read_text().strip())
    if len(sys.argv)>1:
        check(len(sys.argv)==2 and sys.argv[1] in ("rows4","quad","stripe"),"traversal")
        variant=variant.parent/sys.argv[1]
    check(variant.name in NAMES[1:],"projection")
    benchmark(variant)


def benchmark(variant):
    print("selected",variant.name,"slice",CHOICE,"host",digest((IMAGE/"window").read_bytes()))
    names={"stock":IMAGE,variant.name:variant}
    env=settings(CHOICE)
    data=record(prompt(4096),64)
    print("request",digest(data))
    expected=None
    for name,path in names.items():
        check((path/"window").samefile(IMAGE/"window"),"host")
        raw=subprocess.check_output([path/"window","scores"],input=data,env=env,timeout=120)
        check(len(raw)==64*151936*4 and (expected is None or expected==raw),"long logits")
        expected=raw
        print("exact",name,digest((path/(KEY+".archive")).read_bytes()),digest(raw))
    import numpy as np
    ids=np.frombuffer(expected,"<f4").reshape(64,151936).argmax(1).tolist()
    print("IDs",ids)
    with ExitStack() as ctx:
        jobs={key:ctx.enter_context(subprocess.Popen([path/"window","generate"],env=env,
              stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE)) for key,path in names.items()}
        results={key:[] for key in names}
        for j in range(-1,8):
            idle_required()
            for key in list(names)[::1 if j%2==0 else -1]:
                p=jobs[key]
                p.stdin.write(data)
                p.stdin.flush()
                f=p.stdout.readline().split()
                check(list(map(int,f[:3]))==[4096,64,17] and list(map(int,f[7:]))==ids,"reply")
                first,total,gpu=map(float,f[3:6])
                check(0<gpu<=first<total,"timer")
                print("trial",j,key,first,total,gpu)
                if j>=0:results[key].append((first,total,gpu))
        for key,p in jobs.items():
            p.stdin.close()
            check(p.wait(timeout=30)==0 and p.stderr.read().count(b"online calls=433\n")==9,"worker")
    idle_required()
    for key,rows in results.items():print(key,"medians",*map(median,zip(*rows)))
    for i,label in enumerate(("first","total","gpu")):
        pairs=list(zip(*results.values(),strict=True))
        delta=[a[i]-b[i] for a,b in pairs]
        ratio=[a[i]/b[i] for a,b in pairs]
        print(label,"paired saved ms",median(delta),"ratio",median(ratio),
              "wins",sum(x>0 for x in delta),"by order",median(delta[::2]),median(delta[1::2]))
    print("PASS 64 exact rows and all 64 IDs across eight alternating pairs plus warmup")


if __name__=="__main__":
    main()
