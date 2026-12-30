"""E199. Equal-work two-request test, with independent admission and full scores."""
import itertools
from statistics import median
import tempfile
import time
from tokenizers import Tokenizer
from ahead import (np,Path,BASE,ENV,packet,record,subprocess,run,snapshot,folder,digest,require)

EXE=folder("branch")/"window"
PRODUCTS=EXE.with_name("straight.inc").read_text().count("w.ahead->consume(")
require(PRODUCTS in (1,2),"supported group")
ROUTES=(0,15,16)
K=32


def inputs():
    tok=Tokenizer.from_file("models/qwen3/tokenizer.json")
    def make(place,end):
        text="".join(f"At station {j}, passengers boarded the train to {place} in groups of {3+j%11}. "
                     for j in range(120))
        suffix=tok.encode(end).ids
        ids=tok.encode(text).ids[:1024-len(suffix)]+suffix
        require(len(ids)==1024,"branch length")
        return ids
    a=make("Berlin"," If seven groups each have four passengers, the total number is")
    b=make("Vienna"," If nine groups each have six passengers, the total number is")
    return a,b


def pair(a,b,route):
    return packet(a,K,route)+np.asarray(b,"<u4").tobytes()


def coverage(msg,routes,timing):
    require("GPU Apple M3 Max" in msg and "policy=native" in msg,"device")
    schedules=[list(map(int,line.split()[1:])) for line in msg.splitlines() if line.startswith("schedule ")]
    events=[list(map(float,line.split()[1:])) for line in msg.splitlines() if line.startswith("branch ")]
    ahead=[list(map(float,line.split()[1:])) for line in msg.splitlines() if line.startswith("ahead ")]
    require(len(events)==routes.count(16) and len(schedules)==len(ahead)==2*len(routes),"missing pair")
    for i,r in enumerate(routes):
        require(schedules[2*i]==[327,445,0] and schedules[2*i+1]==[327,445-3*PRODUCTS*(r>0),0],"tile count")
        require(ahead[2*i][:2]==[0,0] and ahead[2*i+1][:2]==[3*(r==15)]*2,"producer")
    for count,host,evaluate,overlap in events:
        require(count==3 and np.isfinite([host,evaluate,overlap]).all() and 0<=overlap<=evaluate<=host,"overlap")
        print("prepared",int(count),"host eval overlap ms",host,evaluate,overlap)
    if timing:
        require(sum(e[-1] for e in events)>0,"no overlap")


def check(a,b):
    ref,_=run(BASE,record(a,K)+record(b,K))
    ref=ref.reshape(2,K,-1)
    require(not np.array_equal(ref[0].argmax(1),ref[1].argmax(1)),"independent outputs")
    print("GPU scores",digest(ref.tobytes()))
    cases=[(a,b,r) for r in ROUTES]+[(b,a,16),(a,b,16)]
    model,msg=run(EXE,b"".join(pair(*c) for c in cases))
    coverage(msg,[c[2] for c in cases],False)
    y=model.reshape(len(cases),*ref.shape)
    require(y[0].tobytes()==ref.tobytes() and y[1].tobytes()==y[2].tobytes()==y[4].tobytes(),
            "reference, overlap or isolation")
    valid=True
    for i,(_,_,r) in enumerate(cases):
        target=ref[::-1] if i==3 else ref
        require(y[i,0].tobytes()==target[0].tobytes(),"first branch contamination")
        delta=y[i].astype("f8")-target
        rel=np.linalg.norm(delta,axis=-1)/np.linalg.norm(target.astype("f8"),axis=-1)
        ids=int((y[i].argmax(2)==target.argmax(2)).sum())
        print("pair",i,"route",r,"max relative L2",rel.max(),"ids",ids,"of",2*K)
        valid &= bool(rel.max()<1e-4 and ids==2*K)
    for data in (pair(a,b,16)[:-4],pair(a,b[:-1]+[151936],16),pair(a,b,17),pair(a[:-1],b,16)):
        p=subprocess.run([EXE,"generate"],input=data,capture_output=True,env=ENV,timeout=10)
        require(p.returncode==1 and not p.stdout,"both admissions must precede A")
    print("isolation and four malformed pairs PASS, eligible",int(valid))
    return ref.argmax(2).tolist() if valid else None


def time_pairs(a,b,ids):
    samples={r:[] for r in ROUTES}
    orders=[ROUTES]+list(itertools.permutations(ROUTES))
    routes=[]
    with tempfile.TemporaryFile() as log,subprocess.Popen([EXE,"generate"],stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,stderr=log,env=ENV) as p:
        for i,order in enumerate(orders,-1):
            for r in order:
                time.sleep(2)
                snapshot()
                p.stdin.write(pair(a,b,r))
                p.stdin.flush()
                times=[]
                for k in range(2):
                    row=p.stdout.readline().split()
                    require([int(x) for x in row[:3]]==[1024,K,5] and list(map(int,row[7:]))==ids[k],"IDs")
                    first,total,gpu,allgpu=map(float,row[3:7])
                    require(0<gpu<=first<total and gpu<allgpu<=total and np.isfinite(total),"clock")
                    times.extend((first,total))
                elapsed=times[1]+times[3]
                print("pair_ms",i,r,*times,elapsed)
                routes.append(r)
                if i>=0:samples[r].append(elapsed)
        p.stdin.close()
        require(p.wait(timeout=30)==0,"worker")
        log.seek(0)
        coverage(log.read().decode(),routes,True)
    for r in ROUTES:
        print("median",r,median(samples[r]),"range",min(samples[r]),max(samples[r]))
    for r in (0,15):
        d=[x-y for x,y in zip(samples[r],samples[16],strict=True)]
        print("paired branch savings vs",r,median(d),"wins",sum(x>0 for x in d),"/",len(d))
    print("PASS complete pairs, coverage and IDs")


if __name__=="__main__":
    require(ENV.get("WITH_ANE")=="1","explicit opt in")
    snapshot()
    a,b=inputs()
    print("products",PRODUCTS)
    print("image",digest(EXE.read_bytes()),"requests",digest(record(a,K)+record(b,K)))
    ids=check(a,b)
    if ids is not None:time_pairs(a,b,ids)
    snapshot()
