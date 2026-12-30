"""E224 follow-up. Separate host submissions from redundant short-prompt projection reads."""
import itertools,time
from dual import (BASE,build,invoke,packet,record,parse,read,ENV,subprocess,
                  prompt,np,digest,Path,require,tempfile,snapshot)

def run(root):
    build(root,extra=("-DAIOS_TAIL_TEST",))
    a,b=prompt(16),prompt(21)
    b[0]=42
    smoke=ENV.get('AIOS_CHECK_ONLY')=='1'
    k=4 if smoke else 33
    jobs=[(a,b,k),(prompt(31),[42],4),(b,a,5)]
    raw=invoke(BASE/"window","scores",b"".join(record(ids,n) for x,y,n in jobs for ids in (x,y)))[0]
    pos=0
    gold=[]
    for x,y,n in jobs:
        end=pos+2*n*151936*4
        gold.extend(np.frombuffer(raw[pos:end],"<f4").reshape(2,n,-1).transpose(1,0,2))
        pos=end
    gold=np.array(gold)
    payload=b"".join(packet(*job,r) for r in range(3) for job in jobs)
    raw=invoke(root/"dual","scores",payload)[0]
    choices=[]
    for r,v in enumerate(np.frombuffer(raw,"<f4").reshape(3,*gold.shape)):
        rel=np.linalg.norm(v-gold,axis=2)/np.linalg.norm(gold,axis=2)
        matches=(v.argmax(2)==gold.argmax(2)).sum()
        exact=v.tobytes()==gold.tobytes()
        print("route",r,"bitwise",exact,"max relative",rel.max(),"IDs",matches,"of",rel.size)
        require(r==2 or exact,"serial path changed")
        if matches==rel.size and rel.max()<1e-4:choices.append(r)
    print("fixture",digest(packet(a,b,k)),"eligible",choices)
    if smoke:
        require(choices[:2]==[0,1],"missing exact control")
        print("PASS correctness only, timing skipped")
        return
    results={r:[] for r in choices}
    orders=list(itertools.permutations(choices))
    if len(choices)==2:orders*=3
    snapshot()
    with (root/"log").open("wb") as log,subprocess.Popen([root/"dual","generate"],env=ENV,
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log) as p:
        for j,order in enumerate([choices,*orders],-1):
            for r in order:
                req=packet(a,b,k,r)
                begin=time.monotonic()
                line=read(p,req)
                wall=1000*(time.monotonic()-begin)
                ids,dt,gpu=parse(line,k)
                first=float(line.split()[1])
                require(ids==gold[:k].argmax(2).T.tolist() and 0<first+dt<=wall+.1,"target")
                print("trial",j,r,first,dt,wall)
                if j>=0:results[r].append([first,dt,wall])
        p.stdin.close()
        require(p.wait(timeout=10)==0,"worker")
    for r,t in results.items():
        x=np.array(t)
        print("mode",r,"first decode wall ms",*np.median(x,axis=0),
              "wins vs ordinary",*np.sum(x<results[0],axis=0))
    print("PASS fixed paired history and compared full vocabulary scores")
    snapshot()

if __name__=="__main__":
    snapshot()
    with tempfile.TemporaryDirectory(dir="build/ane") as tmp:run(Path(tmp).resolve())
