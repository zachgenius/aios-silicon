"""E215. Frozen natural prompts. One matched trial per route on each input."""
import time
from panel import read
from learned import prepare,trim
from corpus import splits,cases
from proposal import (require,Path,ENV,snapshot,np,subprocess,tempfile,reference,request,unpack,digest)

ROUTES=(0,6,2,7,8)
K=13
def run(root):
    snapshot()
    _,cal,test=splits()
    prepare(root)
    tags=[c for c,_ in cases()]
    require(len(set(tags))==8 and all(tags.count(c)==12 for c in set(tags)),"strata")
    # The initial request sizes the worker without exposing any test prompt to fitting.
    warm=(cal[0]*6)[:31]
    require(max(map(len,test))<=len(warm),"worker growth")
    answers=[]
    for i in (0,48):
        rows=reference([(ids,K) for ids in test[i:i+48]])
        answers.extend(map(trim,rows))
    print("target",digest(repr(answers).encode()),"early EOS",sum(len(row)<K for row in answers))
    warmGold=trim(reference([(warm,K)])[0])
    rng=np.random.default_rng(215)
    order=rng.permutation(len(test)).tolist()
    panel={}
    for group in range(8):
        snapshot()
        log=root/"times.log"
        jobs=[]
        launched=time.monotonic()
        with log.open("wb") as f,subprocess.Popen([root/"probe","generate"],stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,stderr=f,env=ENV) as worker:
            def execute(i,r):
                ids,gold=(test[i],answers[i]) if i>=0 else (warm,warmGold)
                start=time.monotonic()
                line=read(worker,request(ids,K,r))
                elapsed=(time.monotonic()-start)*1000
                out,v=unpack(line,ids,len(gold))
                require(out==gold and v[2]>=v[1],"greedy target")
                jobs.append((i,r))
                if i>=0:
                    require((i,r) not in panel,"duplicate")
                    panel[i,r]=[elapsed,v[1],v[2]-v[1],int(v[0])]
            try:
                for r in (0,2,7,8):execute(-1,r)
                print("group",group,"launch and four warmups ms",1000*(time.monotonic()-launched))
                for j in range(group*12,group*12+12):
                    # Rotate starts, reverse after each five prompts.
                    rotation=j%5
                    seq=ROUTES[rotation:]+ROUTES[:rotation]
                    for r in (seq if j//5%2==0 else seq[::-1]):execute(order[j],r)
                worker.stdin.close()
                require(worker.wait(timeout=10)==0 and len(jobs)==64,"worker")
            except BaseException:
                worker.stdin.close()
                try:worker.wait(timeout=5)
                except subprocess.TimeoutExpired:worker.kill()
                print(log.read_text()[-700:])
                raise
        trace=log.read_text().splitlines()
        reports=[s.split() for s in trace if s.startswith("draft ")]
        for (i,r),s in zip([job for job in jobs if job[1]],reports,strict=True):
            route,groups,offers,accepted,rows,backs=map(int,s[1:7])
            require(r==route and groups*4==rows and offers==3*groups and accepted<=offers
                    and rows<=4*(K-1) and backs<=groups,"draft work")
            if i>=0:panel[i,r].extend([groups,offers,accepted,backs,float(s[7])])
        for i in order[group*12:group*12+12]:
            panel[i,0].extend([0]*5)
            for r in ROUTES:
                print("row",i,tags[i],r,len(answers[i]),*(round(v,6) for v in panel[i,r]))
    snapshot()
    require(len(panel)==480,"coverage")
    n=sum(len(g)-1 for g in answers)
    base=np.array([panel[i,0] for i in range(96)])
    for r in ROUTES:
        a=np.array([panel[i,r] for i in range(96)])
        require(np.isfinite(a).all() and (a>=0).all(),"latencies")
        print("route",r,"wall first decode p50/p95 ms",np.percentile(a[:,:3],[50,95],axis=0).tolist(),
              "aggregate decode tok/s",1000*n/a[:,2].sum(),"paired wall wins",sum(a[:,0]<base[:,0]),
              "decode wins",sum(a[:,2]<base[:,2]),"covered",sum(a[:,4]>0),
              "groups offers accepted rejects rank_ms",a[:,4:].sum(0).tolist())
    print("PASS 480 outputs, all equal to deployed greedy target after EOS trimming")

if __name__=="__main__":
    require(ENV.get("WITH_ANE")=="1" and not any(k in ENV for k in ("AIOS_TEST_STOP","AIOS_AUDIT_FOUR")),"benchmark flags")
    with tempfile.TemporaryDirectory(dir="build/ane") as tmp:run(Path(tmp).resolve())
