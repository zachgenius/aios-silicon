"""E195. Calibrate one projection with a balanced order and confirm on fresh pairs."""
import ast
from statistics import median
import tempfile
import time
from ahead import (ENV,BASE,EXE,ROUTES,Path,subprocess,sys,prompt,record,packet,coverage,
                   require,digest,snapshot,np)


def panel(checkfile,confirm=None):
    require(ENV.get("WITH_ANE")=="1","opt in")
    checks=Path(checkfile).read_text().splitlines()
    images="images "+digest(BASE.read_bytes())+" "+digest(EXE.read_bytes())
    require(images in checks and checks[-1]=="Suite exit=0","checked images")
    good=[int(s.split()[1]) for s in checks if s.startswith("accuracy ") and s.endswith("eligible 1")]
    require(tuple(good)==ROUTES,"check logits before timing")
    ref=ast.literal_eval(next(s.split(" ids ")[1] for s in checks if s.startswith("reference scores ")))
    a=prompt(4096)
    print(images)
    print("4k+64",digest(record(a,64)),"ids",digest(np.asarray(ref,"<u4").tobytes()))
    if confirm is None:
        # Each route gets each position once. Warmups are not measured.
        base=[0,4,-15,8,15]
        orders=[base]+[base[i:]+base[:i] for i in (2,4,1,3,0)]
    else:
        require(confirm in (4,8,15),"confirmation route")
        orders=[[0,confirm]]+[[confirm,0] if i%2==0 else [0,confirm] for i in range(6)]
    requests=[]
    samples={}
    with tempfile.TemporaryFile() as log,subprocess.Popen([EXE,"generate"],stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,stderr=log,env=ENV) as p:
        for j,order in enumerate(orders,-1):
            for r in order:
                time.sleep(3)
                snapshot()
                p.stdin.write(packet(a,64,r))
                p.stdin.flush()
                f=p.stdout.readline().split()
                require(list(map(int,f[:3]))==[4096,64,17] and list(map(int,f[7:]))==ref,"request or ids")
                first,total,gpu,allgpu=map(float,f[3:7])
                require(np.isfinite([first,total,gpu,allgpu]).all() and
                        0<gpu<=first<total and gpu<allgpu<=total,"clocks")
                print("trial",j,r,first,total,gpu,allgpu,"matched 64")
                requests.append((4096,r))
                if j>=0:samples.setdefault(r,[]).append((first,total,63000/(total-first)))
        p.stdin.close()
        require(p.wait(timeout=30)==0,"worker")
        log.seek(0)
        msg=log.read().decode()
        for msgline in msg.splitlines():
            if msgline.startswith("GPU Apple "):print(msgline)
        for i,(count,host,evaluate,overlap) in enumerate(coverage(msg,requests)):
            print("execution",i,requests[i][1],count,host,evaluate,overlap)
    snapshot()
    for r,v in samples.items():
        print("median",r,*map(median,zip(*v)),"range_first",min(x[0] for x in v),max(x[0] for x in v))
        if r:
            for key,k in (("first",0),("total",1)):
                d=[u[k]-t[k] for u,t in zip(samples[0],v,strict=True)]
                print("paired savings",key,r,median(d),"wins",sum(x>0 for x in d),"/",len(d))
    best=min((r for r in samples if r>0),key=lambda r:median(x[0] for x in samples[r]))
    print("candidate",best)
    print("PASS matched 64 IDs, coverage, order and clocks")


if __name__=="__main__":
    panel(sys.argv[1],int(sys.argv[2]) if len(sys.argv)==3 else None)
