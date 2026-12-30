"""E179. Duplicate only single-row work on full-tile prompts with the E171 host."""
from contextlib import ExitStack
from statistics import median
import re
import subprocess
from attention_verify import IMAGE,settings,record,prompt,digest,check
from perf_window import idle_required


def main():
    idle_required()
    exe=IMAGE/"decodeProfile"
    names=["none","linear","score","value"]
    print("host",digest(exe.read_bytes()),"control",digest((IMAGE/"window").read_bytes()))
    with ExitStack() as ctx:
        jobs={}
        sample=record(prompt(4096),4)
        ref=subprocess.check_output([IMAGE/"window","scores"],env=settings(512),input=sample,timeout=90)
        for name in names:
            env=dict(settings(512),AIOS_DUPLICATE=name)
            p=subprocess.run([exe,"scores"],env=env,input=sample,capture_output=True,timeout=90)
            check(p.returncode==0 and ref==p.stdout,"scores "+p.stderr.decode()[-300:])
            num=int(re.findall(rb"duplicates=(\d+)",p.stderr)[0])
            print(name,"scores",digest(ref),"duplicates",num)
            check(num==3*dict(none=0,linear=197,score=28,value=56)[name],"coverage")
            jobs[name]=ctx.enter_context(subprocess.Popen([exe,"generate"],env=env,stdin=subprocess.PIPE,
                                           stdout=subprocess.PIPE,stderr=subprocess.PIPE))
        k=24
        for n in (4096,512):
            data=record(prompt(n),k)
            print("payload",n,k,digest(data))
            rows={name:[] for name in names}
            ids=None
            for j in range(-1,4):
                idle_required()
                for pos in (0,1,3,2):
                    key=names[(j+pos)%4]
                    job=jobs[key]
                    job.stdin.write(data)
                    job.stdin.flush()
                    f=job.stdout.readline().split()
                    check(list(map(int,f[:3]))==[n,k,n//256+1] and len(f)==7+k,"request")
                    if ids is None:
                        ids=f[7:]
                        print("IDs",n,list(map(int,ids)))
                    check(ids==f[7:],"feedback")
                    a,b,c,d=map(float,f[3:7])
                    check(0<c<d<=b and c<=a<b,"clock")
                    ms=(d-c)/(k-1)
                    print("trial",n,j,key,a,b,c,d,ms)
                    if j>=0:rows[key].append(ms)
            base=median(rows["none"])
            kv=28*2*8*128*4*(n+k/2)
            print("base ms",n,base,"logical weights + KV GB/s",(1191968768+kv)/base/1e6)
            for key in names[1:]:
                delta=[a-b for a,b in zip(rows[key],rows["none"],strict=True)]
                print("extra ms",n,key,median(delta),delta)
        for name,p in jobs.items():
            p.stdin.close()
            check(p.wait(timeout=30)==0,"exit")
            count=dict(none=0,linear=197,score=28,value=56)[name]*(k-1)
            check(p.stderr.read().count(f"duplicates={count}\n".encode())==10,"dispatch count")
    idle_required()
    print("PASS four balanced orders, two lengths, score controls and per-step counts")


if __name__=="__main__":
    main()
