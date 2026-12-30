"""E222. Link eligible prompt products and measure two-job placement on the target."""
import json,time
from dual import (BASE,build,snapshot,digest,read,Path,np,require,invoke,ENV,packet,prompt,
                  tempfile,subprocess,record,parse)
from fanout import discover,linked,body,folder,FLAGS

def frontier():
    base=folder("fanout")
    capture=Path("build/capture/e122")
    src=(BASE/"prefill.inc").read_text()
    require((capture/"prefill.inc").read_text()==src and (base/"prefill.inc").read_text()==src,"allocation")
    a,c=linked(BASE,True)
    slots=json.loads((capture/"prefill-memory.json").read_text())["slots"]
    rows=json.loads((BASE/"manifest.json").read_text())["prefill"]["width"]
    (g,r,d),products=discover(a,c,slots,src,rows,c[-1][1])
    # Only the two-output lowering passed the previous all-tiles precision screen.
    group=products[:2]
    layout={}
    offset=0
    for i,(j,m) in enumerate(group):
        layout[j]=(i,offset)
        offset+=rows*m*4
    code=body(BASE,False,True,False)+body(BASE,True,True,False,layout)
    require(code==(base/"straight.inc").read_text(),"stale schedule")
    for name,sha in (("fanout.inc","b435fc9f96fd2e7817a47643d6ddd0ac01590a5336094675069a1efda6b7928d"),
                     ("ahead.mil","c4a1270459eec66d5ecbe8ca2a421d11a567fe801fecccd43dcf84549b7da914")):
        require(digest((base/name).read_bytes())==sha,"unverified program")
    require(rows==256 and len(group)==2 and (base/"data.bin").samefile(BASE/"data.bin"),"deployment")
    print("gather norm",g,r,"candidate products",products,"lowered",group,"tile",rows)
    # Count complete prompt tiles after the first. State-dependent rows cannot run ahead.
    for lengths in [(16,21),(255,256),(512,),(4096,512),(4096,4096)]:
        ready=sum(max(0,n//rows-1) for n in lengths)
        count=sum((n+rows-1)//rows if n>=32 else 0 for n in lengths)
        work=sum(m*k for op,m,k in a if op==5)*count
        ahead=sum(m*d for j,m in group)*ready
        print("inputs",lengths,"independent streams",len(lengths),"ANE tiles",ready,
              "GPU products replaced",len(group)*ready,"tiled MAC share",ahead/work if work else 0)
    return base

def cases():
    return prompt(4096),prompt(512),33

def check(root):
    a,b,k=cases()
    # Unequal tails, a different second input and a full pair repeated after short input.
    jobs=[(a,b,k),(prompt(255),[42],3),(b,a,5)]
    data=b"".join(record(s,n) for l,r,n in jobs for s in (l,r))
    ref=invoke(BASE/"window","scores",data)[0]
    rows=np.frombuffer(ref,"<f4").reshape(-1,151936)
    offset=0
    gold=[]
    for l,r,n in jobs:
        gold.extend(rows[offset:offset+2*n].reshape(2,n,-1).transpose(1,0,2))
        offset+=2*n
    gold=np.asarray(gold)
    for route in (0,15):
        raw,msg=invoke(root/"dual","scores",b"".join(packet(*job,route) for job in jobs))
        v=np.frombuffer(raw,"<f4").reshape(gold.shape)
        relative=np.linalg.norm(v-gold,axis=2)/np.linalg.norm(gold,axis=2)
        require((route or raw==gold.tobytes()) and np.isfinite(relative).all(),"baseline")
        issued=[tuple(map(int,s.split()[1:3])) for s in msg.splitlines() if s.startswith("ahead ")]
        expected=[15,1,0,0,1,15] if route else [0]*6
        require(issued==[(n,n) for n in expected],"producer/consumer coverage")
        matches=int((v.argmax(2)==gold.argmax(2)).sum())
        print("route",route,"max relative",relative.max(),"IDs",matches,"of",relative.size,"issued",issued)
        if relative.max()>=1e-4 or matches!=relative.size:return None
    return gold[:k].argmax(2).T.tolist()

def calibrate(root):
    base=frontier()
    build(root,base,FLAGS)
    gold=check(root)
    if gold is None:
        print("REJECT precision, GPU fallback")
        return
    a,b,k=cases()
    samples=[[],[]]
    snapshot()
    with (root/"log").open("wb") as log,subprocess.Popen([root/"dual","generate"],env=ENV,
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log) as p:
        for j in range(-1,6):
            for i in ((0,1) if j%2 else (1,0)):
                data=packet(a,b,k,15*i)
                start=time.monotonic()
                line=read(p,data)
                wall=(time.monotonic()-start)*1000
                ids,decode,gpu=parse(line,k)
                require(ids==gold,"history")
                print("trial",j,i,wall,decode,gpu)
                if j>=0:samples[i].append(wall)
        p.stdin.close()
        require(p.wait(timeout=10)==0,"worker exit")
    times=np.array([list(map(float,l.split()[1:])) for l in (root/"log").read_text().splitlines()
                    if l.startswith("ahead ")])
    require(times.shape==(28,5) and np.all(times[:,0]==times[:,1]) and
            times[:,0].sum()==7*16 and np.all(times[:,4]<=times[:,3]),"overlap")
    print("projection calls",times[:,0].sum(),"evaluation and overlap ms incl warmup",*times[:,3:].sum(0))
    delta=np.subtract(*samples)
    print("wall savings ms",*delta,"median",np.median(delta),"wins",sum(delta>0))
    print("PASS exact token histories plus numeric and coverage gates")

if __name__=="__main__":
    require(ENV.get("WITH_ANE")=="1","opt in")
    snapshot()
    with tempfile.TemporaryDirectory(dir="build/ane") as tmp:calibrate(Path(tmp).resolve())
    snapshot()
