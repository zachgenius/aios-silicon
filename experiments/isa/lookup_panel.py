"""E245. Separate decode GPU, encoder and remaining host time."""
from lookup import (image,FLAGS,EXTRA,ISA,Path,tempfile,subprocess,digest,ENV,
                    np,prompt,require,snapshot)
from collections import defaultdict
import re
import sys

def execute(binding):
    root=image()
    source="lookup_bind.mm" if binding else "lookup_panel.mm"
    wire=b"".join(np.array(prompt(n),"<u4").tobytes() for n in (256,))
    if not binding:
        print("inputs",digest(wire))
    with tempfile.TemporaryDirectory(dir="build/isa") as tmp:
        exe=Path(tmp)/"panel"
        subprocess.run(["xcrun","clang++","-std=c++20","-O2","-ffp-contract=off","-fobjc-arc",
                        *FLAGS,*EXTRA,"-DAIOS_LOOKUP","-framework","Metal","-framework","Foundation",
                        "-iquote",root,ISA/source,"-o",exe],check=True,timeout=90)
        print("panel",digest(exe.read_bytes()))
        if binding:
            p=subprocess.run([exe,root,binding],capture_output=True,timeout=75,
                             env=dict(ENV,AIOS_LOOKUP="row",AIOS_TAIL="auto"))
            require(not p.returncode and b"Apple M3 Max" in p.stderr,p.stderr.decode()[-450:])
            print(p.stdout.decode())
            times=defaultdict(list)
            tokens={}
            for line in p.stdout.decode().splitlines():
                if not line.startswith("bind "):
                    continue
                _,r,token,size,*values=line.split()
                if int(r)<0:
                    continue
                require(token==tokens.setdefault(r,token) and len(times[int(size)])==int(r),"bind pairing")
                times[int(size)].append(list(map(float,values)))
            require(len(times)==5 and all(len(x)==12 for x in times.values()),"coverage")
            base=np.array(times[1<<20])
            print("size wall GPU encode remainder ms, paired extra wall, slower count")
            for size in sorted(times):
                a=np.array(times[size])
                print(size,*np.median(a,axis=0).round(5),round(np.median(a[:,0]-base[:,0]),5),
                      int((a[:,0]>base[:,0]).sum()))
            return
        output=Path("build/isa/lookup-panel.out")
        diagnostic=Path("build/isa/lookup-panel.log")
        with output.open("wb") as out, diagnostic.open("wb") as err:
            p=subprocess.run([exe,root],input=wire,stdout=out,stderr=err,timeout=120,
                             env=dict(ENV,AIOS_LOOKUP="both",AIOS_TAIL="auto"))
    log=diagnostic.read_text()
    require(p.returncode==0 and "Apple M3 Max" in log and log.count("tables both row=1 tile=1")==1,log[-400:])
    clocks=re.findall(r"^encoding (\S+) (\S+)$",log,re.M)
    times=defaultdict(list)
    histories={}
    for line,enc in zip(output.read_text().splitlines(),clocks,strict=True):
        label,n,r,m,actual,k,commands,first,total,gpu,allgpu,*ids=line.split()
        n,r,m=int(n),int(r),int(m)
        require(label=="sample" and n==int(actual) and int(k)==len(ids)==32 and
                int(commands)==n//256+1 and ids==histories.setdefault(n,ids),"history or submissions")
        first,total,gpu,allgpu,x,y=map(float,(first,total,gpu,allgpu,*enc))
        values=np.array([first,gpu,total-first,allgpu-gpu,x,y,total-first-(allgpu-gpu)-y])
        require(np.isfinite(values).all() and values[:6].min()>0,"clock")
        if r<0:
            continue
        require(len(times[n,m])==r,"order")
        times[n,m].append(values)
        print("trial",n,r,m,*values.round(5))
    print("columns first firstGPU decode decodeGPU encodingFirst encodingDecode remainingDecode ms")
    for n in (256,):
        print("greedy",n,digest(np.array(histories[n],"<u4").tobytes()))
        base=np.array(times[n,0])
        for m,label in enumerate(("off","rope","row","tile","both")):
            a=np.array(times[n,m])
            require(a.shape==((6),7),"coverage")
            print(n,label,"medians",*np.median(a,axis=0).round(4))
            print(n,label,"saved",*np.median(base-a,axis=0).round(4),
                  "wins",*(base>a).sum(axis=0))
    snapshot()
    print("PASS same resident worker, all five schedules and full histories")

if __name__=="__main__":
    snapshot()
    require(sys.argv[1:] in ([],["bind"],["spaced"]),"panel mode")
    execute(sys.argv[1] if len(sys.argv)>1 else None)
