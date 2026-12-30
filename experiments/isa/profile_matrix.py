"""E153. Differential timing of repeated writes, keeping cache and control effects single."""
from contextlib import ExitStack
from statistics import median
import subprocess
import sys
from probes import folder
from causal_block import ROOT,record,prompt,check,env,digest
from perf_window import idle_required

NAMES=["none","linear","score","value"]


def main(packing=False):
    names=["none","packing","product","both"] if packing else NAMES
    idle_required()
    exe=(folder("shared") if packing else ROOT)/"attribute"
    print("image",digest(exe.read_bytes()))
    sample=record(prompt(4096),4)
    expected=subprocess.check_output([ROOT/"window","scores"],input=sample,env=env("native"),timeout=90)
    data=record(prompt(4096),24)
    print("workload",digest(data),"score control",digest(expected))
    with ExitStack() as ctx:
        jobs={}
        counts={}
        for name in names:
            settings=dict(env("native"),AIOS_DUPLICATE=name)
            p=subprocess.run([exe,"scores"],input=sample,env=settings,capture_output=True,timeout=90)
            check(p.returncode==0 and p.stdout==expected,"profile drift "+name+" "+p.stderr.decode()[-300:])
            count=int(p.stderr.decode().split("duplicates=")[-1])
            check((count==0)==(name=="none"),"coverage")
            print("PASS",name,"4 full rows exact, extra dispatches",count)
            jobs[name]=ctx.enter_context(subprocess.Popen([exe,"generate"],stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=settings))
        rows={k:[] for k in names}
        expected=None
        for j in range(-1,4):
            idle_required()
            for idx in (0,1,3,2):
                name=names[(j+idx)%4]
                job=jobs[name]
                job.stdin.write(data)
                job.stdin.flush()
                f=job.stdout.readline().split()
                check(list(map(int,f[:3]))==[4096,24,17] and len(f)==31,"reply")
                if expected is None:expected=f[7:]
                check(expected==f[7:],"token drift")
                pg,gpu=map(float,f[5:7])
                check(0<pg<gpu,"duration")
                row=(pg,(gpu-pg)/23)
                if j>=0:rows[name].append(row)
                print("GPU ms prefill and per decode",j,name,*row)
        for name,job in jobs.items():
            job.stdin.close()
            check(job.wait(timeout=30)==0,"exit")
            counts[name]=[int(x.split("=")[-1]) for x in job.stderr.read().decode().splitlines()
                          if x.startswith("profile ")]
            check(len(counts[name])==5 and len(set(counts[name]))==1,"counter")
            print("counts",name,counts[name][0])
            if packing:
                repeated={"none":0,"packing":4,"product":1,"both":5}[name]
                check(counts[name][0]==(15*192+196)*repeated,"packed dispatch count")
        for name,values in rows.items():
            print("median GPU ms",name,*map(median,zip(*values)))
            if name!="none":
                diffs=[(x-u,y-v) for (x,y),(u,v) in zip(values,rows["none"],strict=True)]
                print("median paired additional GPU ms",name,*map(median,zip(*diffs)))
        if packing:
            for a,b,factor in (("packing","none",4),("both","product",4),
                               ("product","none",1),("both","packing",1)):
                diffs=[(x[0]-y[0])/factor for x,y in zip(rows[a],rows[b],strict=True)]
                print("additional prefill GPU ms",a,"minus",b,"per repeat",median(diffs),diffs)
    idle_required()
    print("PASS four orders and 24 identical token IDs",list(map(int,expected)))


if __name__=="__main__":
    main("--packing" in sys.argv)
