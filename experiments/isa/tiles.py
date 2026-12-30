"""E231. Matched resident workers, one request at a time. Audit every score before timing."""
import time,random
from contextlib import ExitStack
from grouped import (BASE,ENV,Path,np,require,tempfile,subprocess,digest,record,prompt,
                     snapshot,folder,invoke)
from proposal import unpack
import select

def read(p,data):
    p.stdin.write(data)
    p.stdin.flush()
    require(select.select([p.stdout],[],[],90)[0],"worker timeout")
    line=p.stdout.readline()
    require(line.endswith(b"\n"),"worker output")
    return line

EXTERNAL={"llama":"default","llama32":"auto32","off16":"off16","off32":"off32"}

def bench(names,cases,k,iterations=4,pause=.12,expected=None):
    require(len(cases)*(iterations+1)<=64 and iterations%2==0,"request limit")
    times={}
    histories={}
    rng=random.Random(231)
    with ExitStack() as stack:
        root=Path(stack.enter_context(tempfile.TemporaryDirectory(dir="build/isa")))
        workers={}
        for key,(cmd,env) in names.items():
            f=stack.enter_context((root/key).open("wb"))
            workers[key]=stack.enter_context(subprocess.Popen(cmd,env=env,stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE,stderr=f))
            print("worker",key,digest(Path(cmd[0]).read_bytes()))
        try:
            for ids in cases:
                n=len(ids)
                order=list(names)
                print("fixture",n,k,digest(record(ids,k)))
                for j in range(-1,iterations):
                    if j==-1:snapshot()
                    if j%2==0:rng.shuffle(order)
                    else:order.reverse()
                    for key in order:
                        data=record(ids,k)
                        if key in EXTERNAL:
                            from gap_graph import payload
                            data=payload(EXTERNAL[key],ids,k)
                        time.sleep(pause)
                        start=time.monotonic()
                        line=read(workers[key],data)
                        wall=1000*(time.monotonic()-start)
                        if key in EXTERNAL:
                            first,total,*seq=line.split()
                            first,total=float(first),float(total)
                            out=list(map(int,seq))
                            gpu=0
                        else:
                            out,v=unpack(line,ids,k)
                            if expected is not None:
                                require(v[0]==expected[key],"unexpected submission count")
                            first,total,gpu=v[1:4]
                        dt=total-first
                        require(len(out)==k and 0<first<total<=wall+.2 and np.isfinite(wall),"timing")
                        require(histories.setdefault((n,key),out)==out,"drift")
                        if j>=0:
                            times.setdefault((n,key),[]).append([first,dt,wall,gpu])
                            print("trial",n,j,key,*[round(float(x),5) for x in (first,dt,wall,gpu)])
                ref=histories[n,next(iter(names))]
                for key in names:
                    matches=sum(x==y for x,y in zip(ref,histories[n,key],strict=True))
                    if key not in EXTERNAL:require(matches==k,"history "+key)
                    m=np.array(times[n,key])
                    v=np.median(m,axis=0)
                    speed=np.array(times[n,next(iter(names))])/m if key not in EXTERNAL else None
                    print("summary",n,key,"match",matches,"first total_decode wall firstGPU ms",
                          *[round(float(x),3) for x in v],"decode_tps",round(1000*(k-1)/v[1],2),
                          "wall range",round(min(m[:,2]),2),round(max(m[:,2]),2),
                          "paired first ratio",round(np.median(speed[:,0]),3) if speed is not None else "-")
        finally:
            for p in workers.values():p.stdin.close()
            for key,p in workers.items():
                if p.wait(timeout=40):print((root/key).read_text()[-500:])
        for key,p in workers.items():
            require(not p.returncode,"worker exit")
            log=(root/key).read_text()
            if key in EXTERNAL:
                from gap_graph import placement
                placement(EXTERNAL[key],log,False)
            elif key in ("bound","bound64","p128q32","p64q32","p128q256","p64q256","mixed"):
                require("GPU Apple M3 Max" in log and "bound heads=" in log and "paired=1" in log,
                        "compiled attention placement")
            else:
                require("Apple M3 Max" in log and "policy=native" in log,"placement")
                if key=="selected":require("long schedule tile=256 product=64" in log,"long placement")
                mode=names[key][1].get("AIOS_TAIL","legacy")
                if mode!="legacy":require("compiled tail="+mode in log,"group placement")
    return times

def worker(root,tail="auto",**opt):
    return [root/"window","generate"],dict(ENV,AIOS_TAIL=tail,**opt)

def run():
    snapshot()
    root=folder("grouped")
    short=[prompt(n) for n in (31,7,16,21)]
    long=[prompt(n) for n in (289,32,33,63,64,65,128,129,255,256,257,287)]
    for cases,modes in ((short,("legacy","2","4","8","tile")),(long,("legacy","auto"))):
        gold=invoke(BASE,cases,8)
        eligible={}
        for mode in modes:
            out=invoke(root,cases,8,mode)
            equal=gold.tobytes()==out.tobytes()
            print("audit",mode,len(cases),"exact",equal,"same ids",int((gold.argmax(2)==out.argmax(2)).sum()),
                  "max absolute logit error",float(np.max(np.abs(gold-out))))
            require(equal or mode=="tile","precision")
            if equal:eligible[mode]=worker(root,mode)
        bench(eligible,cases,8)
    snapshot()
    print("PASS eligible routes, resident bounds and histories")

if __name__=="__main__":run()
