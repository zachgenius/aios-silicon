"""E211. Compile an opt-in assignment and verification schedule from reviewed local panels."""
import ast,struct,time
from panel import read
from companion import fixture,search,vm
from four import lower
from proposal import (build,Tokenizer,Path,snapshot,ENV,require,tempfile,subprocess,reference,
                      unpack,np,digest,prompt)

# Tie placement to both completed panels and to the full-row equality check.
HASHES={
    "companion":"a3182237788d209fad413428ab58401346c9e2c1206f92c647acecaa2cb3d827",
    "companion-repeat":"e171434d072762993d9a52f88ad77adf7323a58d657ded71fdfcd503c8d3d4a3",
    "four":"38983a52facfa2eb3f5d207abaa21b9e237047e68d515b4715eb58bd15b1b286",
    "four-bench":"83ea399c2e9d4c27c5310b59d37812514e8e233f6ae87dead6e2602eb574558e",
    "four-repeat":"2a5fdd7c77df3f89fe8651bd9aaaf0489dbcd362766d0d5c167095b6c7a8aa80"}

def decide(files,independent,compatible):
    if not compatible or any(digest(files.get(n,b""))!=h for n,h in HASHES.items()):return False,0
    panels={k:v.decode().splitlines() for k,v in files.items()}
    shared="rows 44 audit True" in panels["four"]
    for name in ("four-bench","four-repeat"):
        result={}
        for l in panels[name]:
            if l.startswith("summary "):
                p=l.split()
                result[int(p[1]),int(p[2])]=float(p[7]),int(p[10]),ast.literal_eval(l[l.index("["):])
        for i in (0,2):
            speed,wins,work=result[i,2]
            shared &= (wins>=3 and speed>result[i,0][0] and speed>result[i,5][0]
                       and work[1]==work[2] and work[4]==0 and work[5]>0)
    side=independent
    for name in ("companion","companion-repeat"):
        med=[l.split()[7:] for l in panels[name] if l.startswith("medians wall")]
        # Prefer the overlapping device only when it reduces the median
        # decode interval and wins most of the paired wall trials.
        side &= (float(med[2][1])<float(med[0][1]) and int(med[2][-4])>6)
    return shared,2 if side else 0

def compile_plan(root):
    files={n:Path(f"results/2026-12-24-{n}.txt").read_bytes() for n in HASHES
           if Path(f"results/2026-12-24-{n}.txt").exists()}
    require(decide({},True,True)==(False,0) and decide(files,True,False)==(False,0)
            and decide(files,False,True)[1]==0 and decide(dict(files,four=b"bad"),True,True)==(False,0),
            "unsafe admission")
    lower(root)
    shared,side=decide(files,True,True)
    print("plan share",shared,"independent scores",side,"negative controls PASS")
    (root/"policy.inc").write_text(f"static constexpr bool share={int(shared)};\nstatic constexpr unsigned sideRoute={side};\n")
    (root/"side").mkdir()
    jobs,ref=fixture(root/"side")
    build(root,("-DAIOS_WIDE","-DAIOS_POLICY","-DAIOS_COMPANION","-framework","QuartzCore"),
          "experiments/ane/companion.mm")
    print("policy",digest((root/"policy.inc").read_bytes()))
    return jobs,ref,side,shared

def run(root):
    snapshot()
    jobs,ref,side,shared=compile_plan(root)
    tok=Tokenizer.from_file("models/qwen3/tokenizer.json")
    # New cycle, arithmetic and prose. Long control preserves the known suffix.
    cases=[(tok.encode(text).ids,k) for text,k in (
        (" north south east west"*16,33),
        ("I put 28 pears into four equal piles. Each pile has",17),
        ("At dusk the harbor lights flickered across the water. A fisherman",17))]
    cases.append((prompt(4096),17))
    cases.append((tok.encode(" red blue green yellow"*16).ids,33))
    targets=reference(cases)
    for (ids,k),out in zip(cases,targets):
        print("fixture",len(ids),k,digest(np.asarray(ids,"<u4").tobytes()),digest(np.asarray(out,"<u4").tobytes()))
    timings={}
    saved={}
    visits=[]
    start=time.monotonic()
    with (root/"log").open("wb") as log,subprocess.Popen([root/"probe"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
            stderr=log,env=ENV) as p:
        def step(i,r):
            ids,k=cases[i]
            begin=time.monotonic()
            line=read(p,struct.pack("<"+"I"*(3+len(ids)),r,len(ids),k,*ids))
            out,t=unpack(line,ids,k)
            raw=p.stdout.read(16384)
            scores=np.frombuffer(raw,"<f2").reshape(128,64).T.astype("f8")
            model=0 if r==0 else side if r==6 else 2
            _,tried=search(jobs,scores)
            elapsed=(time.monotonic()-begin)*1000
            require(saved.setdefault(model,raw)==raw and np.linalg.norm(scores-ref)/np.linalg.norm(ref)<.01,"score")
            require(out==targets[i] and t[2]>t[1],"GPU token identity")
            visits.append((i,r,model))
            return elapsed,t[2]-t[1],int(t[0])
        try:
            for r in (0,2,6):step(0,r)
            print("launch and warmup ms",(time.monotonic()-start)*1000)
            orders=((0,2,6),(2,6,0),(6,0,2),(6,2,0))
            require(len(visits)+sum(map(len,orders))*len(cases)<=64,"job budget")
            for trial,order in enumerate(orders):
                snapshot()
                for i in range(len(cases)):
                    for r in order:
                        row=step(i,r)
                        require(row[0]<3000,"warm three second result deadline")
                        timings.setdefault((i,r),[]).append(row)
                        print("trial",trial,i,r,*row)
            p.stdin.close()
            require(p.wait(timeout=10)==0,"worker")
        except BaseException:
            p.stdin.close()
            try:p.wait(timeout=3)
            except subprocess.TimeoutExpired:p.kill()
            print((root/"log").read_text()[-600:])
            raise
    logs=(root/"log").read_text().splitlines()
    records=[l.split() for l in logs if l.startswith("companion ")]
    require(len(visits)==63 and all(int(l[1])==i+1 and int(l[2])==m
            for i,(l,(_,_,m)) in enumerate(zip(records,visits,strict=True))),"side tickets")
    work={}
    reports=[l.split() for l in logs if l.startswith("draft ")]
    for (i,r,_),p in zip([job for job in visits if job[1]],reports,strict=True):
        v=list(map(int,p[2:7]))
        require(int(p[1])==r and work.setdefault((i,r),v)==v,"repeat work")
        if r==6:require(v[4]<=1 and (shared or v[0]==0),"rollback bound")
    if shared:
        require(work[4,6][2]>0 and work[1,6][0]==0 and work[2,6][0]==0,"control coverage")
    decisions=[]
    for model,raw in saved.items():
        scored,tried=search(jobs,np.frombuffer(raw,"<f2").reshape(128,64).T.astype("f8"))
        vmrows=vm.run(scored,"check")
        require([j.verify(row) for j,row in zip(scored,vmrows,strict=True)]==tried,"search")
        decisions.append([t[-1] for t in tried])
        print("scorer",model,"correct",sum(t[-1]==g for t,(_,g,*_) in zip(tried,jobs)),"of 24 feasible")
    require(all(row==decisions[0] for row in decisions),"assignment disagreement")
    for i,(_,k) in enumerate(cases):
        for r in (0,2,6):
            data=np.asarray(timings[i,r])
            base=np.asarray(timings[i,0])
            print("summary",i,r,"median wall",np.median(data[:,0]),"decode tok/s",
                  (k-1)*1000/np.median(data[:,1]),"wall wins",sum(data[:,0]<base[:,0]),"of",len(data),
                  "draft work",work.get((i,r),[]))
    print("PASS combined schedule and reference tokens",sum(map(len,timings.values())))
    snapshot()

if __name__=="__main__":
    require(ENV.get("WITH_ANE")=="1","opt in")
    with tempfile.TemporaryDirectory(dir="build/ane") as tmp:run(Path(tmp).resolve())
