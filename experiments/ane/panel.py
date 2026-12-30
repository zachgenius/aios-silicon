"""E208. Whole requests, paired warm workers and device-wide counter deltas."""
import json,os,select,time
from contextlib import ExitStack
from proposal import (build,request,reference,unpack,ENV,Path,np,require,digest,
                      snapshot,tempfile,subprocess,prompt)

def read(p,payload):
    p.stdin.write(payload)
    p.stdin.flush()
    require(select.select([p.stdout],[],[],90)[0],"worker timeout")
    line=p.stdout.readline()
    require(line.endswith(b"\n"),"worker failed")
    return line

def start(stack,cmd,stderr):
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=stderr,env=ENV)
    def cleanup():
        if p.poll() is None:p.kill()
        p.wait()
    stack.callback(cleanup)
    return p

def main(root,stack):
    snapshot()
    inputs=build(root)
    cases=[(inputs[0],32),(inputs[2],16),(prompt(4096),16)]
    gold=reference(cases)
    for (ids,k),out in zip(cases,gold):
        print("fixture",len(ids),k,digest(request(ids,k,0)),digest(np.array(out,"<u4").tobytes()))
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-fobjc-arc","-framework","Foundation",
                    "-lIOReport","experiments/ane/energy.mm","-o",root/"sample"],check=True)
    meter=start(stack,[root/"sample"],None)
    def sample():
        data=json.loads(read(meter,b"x"))
        result=[]
        for name,unit,scale in (("CPU Energy","mJ",1),("GPU Energy","nJ",1e-6),("ANE0","mJ",1)):
            u,value=data[name]
            require(u==unit and value>=0,"energy unit or counter")
            result.append(value*scale)
        require(data["thermal"]<3 and data["seconds"]>0,"device state")
        return np.array([data["seconds"],data["thermal"],*result])
    routes=(0,1,2,4)
    workers={}
    logs={}
    def execute(r,i):
        ids,k=cases[i]
        start=time.monotonic()
        line=read(workers[r],request(ids,k,r))
        wall=(time.monotonic()-start)*1000
        tokens,values=unpack(line,ids,k)
        require(tokens==gold[i] and values[2]>values[1],"target identity")
        return [wall,values[0],values[1],values[2],values[2]-values[1],values[4]-values[3]]
    for r in routes:
        logs[r]=root/f"log{r}"
        with logs[r].open("wb") as log:
            tick=time.monotonic()
            workers[r]=start(stack,[root/"probe","generate"],log)
            execute(r,2) # Allocate for maximum span once, force model setup.
            print("first 4K request incl launch ms",r,1000*(time.monotonic()-tick))
            execute(r,0)
    def idle():
        sample()
        time.sleep(.8)
        result=sample()
        print("idle s thermal CPU GPU ANE mJ",*result)
        return result[2:]/result[0]
    rates=[idle()]
    results={}
    # Balanced positions and first-order carry-over. The same workers service all requests.
    print("trial route case wall_ms submits first_ms total_ms decode_ms gpu_decode_ms span_s thermal CPU_mJ GPU_mJ ANE0_mJ")
    for trial,order in enumerate(((0,1,4,2),(1,2,0,4),(2,4,1,0),(4,0,2,1))):
        snapshot()
        for i in range(3):
            for r in order:
                sample()
                values=execute(r,i)
                counters=sample()
                row=np.array([*values,*counters])
                print(trial,r,i,*row)
                results.setdefault((r,i),[]).append(row)
    rates.append(idle())
    background=np.mean(rates,axis=0)
    for r in routes:
        workers[r].stdin.close()
        _,status,usage=os.wait4(workers[r].pid,0)
        workers[r].returncode=os.waitstatus_to_exitcode(status)
        require(workers[r].returncode==0,"worker exit")
        print("peak RSS bytes",r,usage.ru_maxrss)
        lines=logs[r].read_text().splitlines()
        costs=[s.split()[2:] for s in lines if s.startswith("draft ")]
        require(len(costs)==(14 if r else 0),"draft rows")
        for l in lines:
            if l.startswith("rank prepare"):print(r,l)
        for i,(_,k) in enumerate(cases):
            t=np.array(results[r,i])
            median=np.median(t,axis=0)
            savings=np.array(results[0,i])[:,0]-t[:,0]
            energy=(t[:,8:]-t[:,6:7]*background)/k
            print("median",r,i,"wall ms",median[0],"decode tok/s",(k-1)*1000/median[4],
                  "paired savings ms",np.median(savings),"wins",int(sum(savings>0)),
                  "idle-adjusted CPU GPU ANE mJ/output",*np.median(energy,axis=0))
            if r:
                log=np.array(costs[2+i::3],dtype=float)
                require(log.shape==(4,6) and (log[:,:5]==log[0,:5]).all(),"draft repeat")
                print("groups offers accepts verifier_rows_before_fallback rollbacks rank_ms",*np.median(log,axis=0))
    print("PASS 48 paired requests with exact token identity")
    snapshot()

if __name__=="__main__":
    require(ENV.get("WITH_ANE")=="1","opt in")
    with tempfile.TemporaryDirectory(dir="build/ane") as tmp,ExitStack() as stack:
        main(Path(tmp).resolve(),stack)
