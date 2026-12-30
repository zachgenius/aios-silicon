"""E210. Paired serial and shared-weight verification with one resident worker."""
import time
from panel import read
from four import prepare
from proposal import (Path,snapshot,ENV,require,tempfile,subprocess,reference,
                      request,unpack,np,digest,prompt)

def measure(root,cases,routes,orders):
    targets=reference(cases)
    for (ids,k),gold in zip(cases,targets):
        print("case",len(ids),k,digest(request(ids,k,0)),digest(np.asarray(gold,"<u4").tobytes()))
    results={}
    jobs=[]
    start=time.monotonic()
    with (root/"log").open("wb") as f,subprocess.Popen([root/"probe","generate"],env=ENV,
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=f) as p:
        def execute(i,r):
            ids,k=cases[i]
            begin=time.monotonic()
            line=read(p,request(ids,k,r))
            elapsed=(time.monotonic()-begin)*1000
            out,v=unpack(line,ids,k)
            require(out==targets[i] and v[2]>v[1],"greedy reference")
            jobs.append((i,r))
            return elapsed,v[2]-v[1],v[4]-v[3],int(v[0])
        largest=max(range(len(cases)),key=lambda i:len(cases[i][0])+cases[i][1])
        execute(largest,0)
        print("first request ms",1000*(time.monotonic()-start))
        for r in routes:execute(0,r)
        for trial,order in enumerate(orders):
            snapshot()
            for i in range(len(cases)):
                for r in order:
                    row=execute(i,r)
                    print("timing",trial,i,r,*row)
                    results.setdefault((i,r),[]).append(row)
        p.stdin.close()
        require(p.wait(timeout=10)==0 and len(jobs)<=64,"worker")
    logs=(root/"log").read_text().splitlines()
    stats=[s.split() for s in logs if s.startswith("draft ")]
    windows=[int(s.split()[1]) for s in logs if s.startswith("windows ")]
    counts={}
    for (i,r),stat,w in zip([(i,r) for i,r in jobs if r],stats,windows,strict=True):
        require(int(stat[1])==r,"route")
        value=[*map(int,stat[2:7]),w]
        require(counts.setdefault((i,r),value)==value,"work changed")
    for i,(_,k) in enumerate(cases):
        for r in routes:
            t=np.asarray(results[i,r])
            base=np.asarray(results[i,0])
            require(len(t)==len(orders),"panel")
            wall,decode,gpu,submits=np.median(t,axis=0)
            print("summary",i,r,"wall",wall,"decode tok/s",(k-1)*1000/decode,
                  "decode wins",sum(t[:,1]<base[:,1]),"wall wins",sum(t[:,0]<base[:,0]),
                  "groups offers accepts checked rejects windows",counts.get((i,r),[]))
        if 5 in routes:
            require(counts[i,5][-1]==0 and counts[i,2][-1]>0 and
                    counts[i,5][:-1]==counts[i,2][:-1],"serial control")
    print("PASS timed identity",sum(map(len,results.values())))

if __name__=="__main__":
    require(ENV.get("WITH_ANE")=="1","opt in")
    snapshot()
    with tempfile.TemporaryDirectory(dir="build/ane") as tmp:
        root=Path(tmp).resolve()
        a,b,c,d=prepare(root)
        measure(root,[(a,33),(c,17),(prompt(4096),17)],(0,5,2,4),
                ((0,5,4,2),(5,2,0,4),(2,4,5,0),(4,0,2,5)))
    snapshot()
