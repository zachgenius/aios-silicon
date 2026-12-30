"""E229. Short causal prefill and greedy continuation without known output tokens."""
from curve_dense import (compile_curve,BASE,pack,schedule,fixed,ENV,Path,require,tempfile,subprocess,
                         np,prompt,record,digest,snapshot,random,median)

def run(root):
    profile=Path("results/2026-12-24-e227-schedule.txt")
    costs={int(f[2]):float(f[6]) for line in profile.read_text().splitlines()
           if line.startswith("profile 31 ") for f in [line.split()]}
    require(len(costs)==15,"missing timing")
    print("profile",digest(profile.read_bytes()),costs)
    jobs=[]
    wire=bytearray()
    rng=random.Random(229)
    for n in (1,7,16,21,31):
        ids=prompt(n) if n>1 else [42]
        count=8
        ref=subprocess.run([BASE/"window","scores"],input=record(ids,count),env=ENV,capture_output=True,
                           check=True,timeout=45).stdout
        gold=np.frombuffer(ref,"<f4").reshape(count,151936)
        require(np.isfinite(gold).all(),"oracle")
        plans={"serial":[1]*n,"grid4":fixed(n,4,True),"grid8":fixed(n,8,True),"planned":schedule(n,costs)}
        require(all(c==1 or 12<=c<=18 for plan in plans.values() for c in plan),"non-grid profile")
        print("prompt",ids,"scores",digest(ref),"continuation",gold.argmax(1).tolist(),"plans",plans)
        wire+=pack([n,count,*ids])+ref
        order=list(plans)
        for t in range(-1,6 if n>1 else 0):
            if t%2==0:rng.shuffle(order)
            else:order.reverse()
            for label in order:
                jobs.append((n,t,label))
                wire+=pack([len(plans[label]),*plans[label]])
        wire+=pack([0])
    snapshot()
    cmd=[root/"curve",BASE,"first"]
    for data,reason in (([32,1],"short bounds"),([1,65],"short bounds"),
                       ([1,1,42,*([0]*151936),1,19],"prompt group"),
                       ([1,1,42,*([0]*151936),1,12],"prompt coverage")):
        p=subprocess.run(cmd,input=pack(data),capture_output=True,env=ENV,timeout=40)
        require(p.returncode==1 and reason.encode() in p.stderr,"invalid request")
    print("PASS admission and exact coverage guards")
    p=subprocess.run(cmd,input=wire,capture_output=True,env=ENV,timeout=240)
    if p.returncode:print(p.stderr.decode()[-1200:])
    require(p.returncode==0,"short worker")
    times={}
    for (n,t,label),line in zip(jobs,p.stdout.decode().splitlines(),strict=True):
        name,length,w,g=line.split()
        require(name=="first" and int(length)==n and 0<float(g)<=float(w)<10000,"timing")
        if t>=0:
            print("first",n,t,label,w,g)
            times.setdefault((n,label),[]).append((float(w),float(g)))
    print("PASS exact serial scores and IDs for",len(jobs),"requests x",count,"outputs")
    for (n,label),samples in times.items():
        wall,gpu=np.array(samples).T
        base=np.array(times[n,"serial"])[:,0]
        print("prefill",n,label,"wall GPU ms",round(median(wall),4),round(median(gpu),4),
              "paired vs serial",round(median(base/wall),3),"wins",int((wall<base).sum()),"/",len(wall))

if __name__=="__main__":
    snapshot()
    with tempfile.TemporaryDirectory(dir="build/ane") as temp:
        root=Path(temp).resolve()
        compile_curve(root)
        run(root)
    snapshot()
