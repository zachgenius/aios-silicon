"""E221. Exact two-stream decoding with one set of weight loads and two KV banks."""
import struct,time
from panel import read
from four import lower
from proposal import BASE,FLAGS,ENV,Path,np,require,tempfile,subprocess,digest,record,unpack,prompt,snapshot

def build(root,base=BASE,extra=()):
    lower(root,2)
    for p in base.iterdir():
        if p.name=="data.bin" or p.suffix in (".archive",".metallib",".inc",".mil"):
            (root/p.name).hardlink_to(p)
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-fobjc-arc","-ffp-contract=off",*FLAGS,
                    "-DAIOS_JOIN_KV","-DAIOS_DUAL","-DAIOS_TWO",*extra,"-framework","Metal",
                    "-framework","Foundation","-iquote",root,"experiments/ane/dual.mm","-o",root/"dual"],check=True)
    print("worker",digest((root/"dual").read_bytes()))

def packet(a,b,k,r=0):
    return struct.pack("<4I",len(a),len(b),k,r)+np.asarray(a+b,"<u4").tobytes()

def invoke(exe,mode,data):
    p=subprocess.run([exe,mode],input=data,env=ENV,capture_output=True,timeout=180)
    require(p.returncode==0,p.stderr.decode()[-500:])
    return p.stdout,p.stderr.decode()

def verify(root):
    rng=np.random.default_rng(221)
    def other(n):return rng.integers(2,120000,n).tolist()
    a,b=prompt(16),other(37)
    cases=[(prompt(4096),other(497),4),(a,b,7),(b,a,7),([42],other(31),3),
           (other(32),prompt(256),2),(a,b,7),(a,a,1)]
    gold,_=invoke(BASE/"window","scores",b"".join(record(s,k) for l,r,k in cases for s in (l,r)))
    wanted=[]
    start=0
    for _,_,k in cases:
        end=start+2*k*151936*4
        wanted.append(np.frombuffer(gold[start:end],"<f4").reshape(2,k,-1).transpose(1,0,2).tobytes())
        start=end
    actual,_=invoke(root/"dual","scores",b"".join(packet(*c) for c in cases))
    require(start==len(gold) and b"".join(wanted)==actual,"dual logit mismatch")
    print("PASS bitwise logits",len(actual)//4,digest(actual))
    for raw in (b"x",packet([],a,1),packet(a,b,65),packet(a,b,0),packet(a,b,1,1),
                packet(a,[151936],1),packet([0]*4097,b,1),packet(a,b,1)[:-1]):
        p=subprocess.run([root/"dual","generate"],input=raw,capture_output=True,timeout=10,env=ENV)
        require(p.returncode==1 and not p.stdout,"invalid job")
    print("PASS eight invalid inputs")

def parse(line,k):
    f=line.split()
    require(len(f)==4+2*k and int(f[0])==1,"pair submissions")
    first,decode,gpu=map(float,f[1:4])
    require(0<gpu<=decode and first>0,"pair timing")
    return [list(map(int,f[4:4+k])),list(map(int,f[4+k:]))],decode,gpu

def bench(root):
    k=33
    rng=np.random.default_rng(222)
    cases=[(prompt(n),rng.integers(2,120000,m).tolist()) for n,m in ((4096,512),(16,21))]
    snapshot()
    with (root/"log").open("wb") as log,subprocess.Popen([BASE/"window","generate"],env=ENV,
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log) as solo,subprocess.Popen(
            [root/"dual","generate"],env=ENV,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log) as pair:
        for a,b in cases:
            data=packet(a,b,k)
            print("fixture",len(a),len(b),digest(data))
            times=[[],[]]
            gold=None
            for trial in range(-1,6):
                for route in ((0,1) if trial%2 else (1,0)):
                    t=time.monotonic()
                    if route:
                        tokens,decode,gpu=parse(read(pair,data),k)
                    else:
                        response=[read(solo,record(s,k)) for s in (a,b)]
                        serial=[unpack(line,s,k) for line,s in zip(response,(a,b))]
                        tokens=[ids for ids,_ in serial]
                        decode=sum(v[2]-v[1] for _,v in serial)
                        gpu=sum(v[4]-v[3] for _,v in serial)
                    wall=(time.monotonic()-t)*1000
                    if gold is None:gold=tokens
                    require(tokens==gold and wall>=decode,"token or clock")
                    print("trial",trial,len(a),route,wall,decode,gpu)
                    if trial>=0:times[route].append((wall,decode,gpu))
            x,y=np.array(times)
            print("summary",len(a),"serial and shared aggregate decode tok/s",
                  *(2000*(k-1)/np.median(t[:,1]) for t in (x,y)),
                  "median wall ms",*(np.median(t[:,0]) for t in (x,y)),
                  "paired wins wall decode gpu",*((x>y).sum(0)))
        for p in (solo,pair):
            p.stdin.close()
            require(p.wait(timeout=10)==0,"exit")
    print("PASS identical histories and single autonomous decode submission per pair")
    snapshot()

if __name__=="__main__":
    snapshot()
    with tempfile.TemporaryDirectory(dir="build/ane") as tmp:
        root=Path(tmp).resolve()
        build(root)
        verify(root)
        bench(root)
