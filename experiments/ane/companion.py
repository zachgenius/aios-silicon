"""E209. Independent assignment ranking during a joined Metal request."""
import struct,time
from choices import vm,replace
from proposal import (table,fp,bank,Tokenizer,BASE,FLAGS,ENV,Path,np,require,digest,
                      snapshot,tempfile,subprocess,reference,unpack,prompt)

# Two new paraphrases per candidate. Preserve the original kits and costs.
CLUES=[
    ("mend a torn book spine with liquid adhesive","join two pieces of cardboard without a stapler"),
    ("turn the tumbler in a padlock","release a bicycle lock by inserting metal"),
    ("lash a canoe to a post","haul cargo from a pit using a thick cord"),
    ("wrap a leaking hose with a sticky roll","fasten wrapping paper using a clear strip"),
    ("stretch out under a duvet","take an afternoon nap on a mattress"),
    ("settle on a seat with armrests","pull up a seat at the counter"),
    ("organize my stationery at a workstation","keep a computer and files in my study"),
    ("set places for a banquet","serve lunch to six guests around one surface")]

def fixture(root):
    tok=Tokenizer.from_file("models/qwen3/tokenizer.json")
    embed=table()
    def vec(s):
        v=fp(embed[tok.encode(" "+s).ids]).mean(0)
        return v/np.linalg.norm(v)
    keys=np.zeros((128,1024))
    lines=(vm.VM/"fixtures/challenge.tsv").read_text().splitlines()
    for k,l in enumerate(lines):keys[k]=vec(" ".join(l.split("\t")[:2]))
    jobs=[]
    for i,(job,gold,style) in enumerate(vm.panel("challenge")):
        base=i//8*4
        for a,b in ((gold//4,gold%4),(gold%4,gold//4)):
            pair=(CLUES[base+a][style],CLUES[base+b][style])
            jobs.append((replace(job,prompts=pair,allowance=0),4*a+b,style,base))
    q=np.array([vec(s) for j,*_ in jobs for s in j.prompts],"<f2")
    bank(root,keys)
    q.T.tofile(root/"queries.bin")
    return jobs,q.astype("f8")@keys.astype("<f2").astype("f8").T

def build(root):
    for p in BASE.iterdir():
        if p.name=="data.bin" or p.suffix in (".archive",".metallib",".inc"):
            (root/p.name).hardlink_to(p)
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-fobjc-arc","-ffp-contract=off",*FLAGS,
                    "-DAIOS_JOIN_KV","-DAIOS_COMPANION","-framework","Metal","-framework","Foundation",
                    "-framework","QuartzCore","-framework","IOSurface","-iquote",root,
                    "experiments/ane/companion.mm","-o",root/"probe"],check=True)

def search(jobs,scores):
    tried=[]
    scored=[]
    for i,(job,gold,style,b) in enumerate(jobs):
        prior=tuple(scores[2*i:2*i+2,b:b+4].ravel())
        j=replace(job,prior=prior)
        order=vm.rank(prior)
        stop=next(n for n,p in enumerate(order) if j.allowed(p))
        require(stop<12,"budget")
        tried.append(order[:stop+1])
        scored.append(j)
    return scored,tried

def main(root):
    snapshot()
    build(root)
    before=time.monotonic()
    jobs,ref=fixture(root)
    prep=time.monotonic()-before
    ids=prompt(4096)[:8]
    target,=reference([(ids,9)])
    print("inputs",digest((root/"queries.bin").read_bytes()),"fixture preparation ms",1000*prep)
    routes=[(i+j)%3 for i in range(13) for j in range(3)]
    measured={r:[] for r in range(3)}
    saved={}
    launch=time.monotonic()
    with (root/"log").open("wb") as log,subprocess.Popen([root/"probe"],env=ENV,stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,stderr=log) as p:
        try:
            for i,r in enumerate(routes):
                start=time.monotonic()
                p.stdin.write(struct.pack("<9I",r,*ids))
                p.stdin.flush()
                tokens,values=unpack(p.stdout.readline(),ids,9)
                raw=p.stdout.read(128*64*2)
                scores=np.frombuffer(raw,"<f2").reshape(128,64).T.astype("f8")
                scored,tried=search(jobs,scores)
                elapsed=(time.monotonic()-start)*1000
                require(tokens==target and np.isfinite(scores).all(),"outputs")
                key=(r,(i+1)%2)
                require(saved.setdefault(key,raw)==raw,"same placement inconsistent")
                require(np.linalg.norm(scores-ref)/np.linalg.norm(ref)<.01,"stale or inaccurate")
                if i<3:print("initial",r,elapsed)
                else:
                    require(elapsed<2000,"warm two second result deadline")
                    measured[r].append([elapsed,values[2]-values[1]])
            p.stdin.close()
            require(p.wait(timeout=10)==0,"worker")
        except BaseException:
            p.stdin.close()
            try:p.wait(timeout=3)
            except subprocess.TimeoutExpired:p.kill()
            print((root/"log").read_text()[-700:])
            raise
    print("whole panel incl shared fixture and worker startup s",time.monotonic()-launch+prep)
    log=(root/"log").read_text().splitlines()
    print(next(l for l in log if l.startswith("setup_ms")))
    rows=np.array([list(map(float,l.split()[1:])) for l in log if l.startswith("companion ")])
    require(rows.shape==(len(routes),5) and list(rows[:,0])==list(range(1,len(routes)+1))
            and list(rows[:,1])==routes and np.isfinite(rows).all() and (rows[:,2]>0).all()
            and (rows[:,3]<=np.minimum(rows[:,2],rows[:,4])+1e-6).all(),"measurement")
    for shift in range(2):require(saved[1,shift]==saved[2,shift],"overlap changed scores")
    baseline=np.array(measured[0])[:,0]
    answers=[]
    for r in range(3):
        a=np.frombuffer(saved[r,0],"<f2").reshape(128,64).T.astype("f8")
        b=np.frombuffer(saved[r,1],"<f2").reshape(128,64).T.astype("f8")
        print("column shift",r,"different",np.count_nonzero(a!=b),"max abs",abs(a-b).max())
        require(saved[r,0]==saved[r,1],"shift changed scores")
        require(search(jobs,a)[1]==search(jobs,b)[1],"placement changed search")
        error=np.linalg.norm(a-ref)/np.linalg.norm(ref)
        require(error<.01,"score accuracy")
        scored,tried=search(jobs,a)
        controls=vm.run(scored,"check")
        require([j.verify(row) for j,row in zip(scored,controls,strict=True)]==tried,"VM trace")
        legal=sum(j.allowed(g) for j,g,*_ in jobs)
        good=sum(t[-1]==g for t,(_,g,*_) in zip(tried,jobs))
        answers.append([t[-1] for t in tried])
        t=np.array(measured[r])
        cost=rows[3:][rows[3:,1]==r,2:]
        print("route",r,"relative",error,"correct",good,"of",legal,"nodes",sum(map(len,tried)))
        print("wall and decode incl rank ms",t.tolist())
        print("medians wall decode rank overlap GPU ms",*np.median(t,axis=0),*np.median(cost,axis=0),
              "overlap fraction",cost[:,1].sum()/cost[:,0].sum(),"wins vs tiled",sum(t[:,0]<baseline),
              "warm correct/s",good*1000/np.mean(t[:,0]))
    require(answers[0]==answers[1]==answers[2],"device changed decisions")
    print("PASS tokens, VM search and 39 generation tickets")
    snapshot()

if __name__=="__main__":
    require(ENV.get("WITH_ANE")=="1","opt in")
    with tempfile.TemporaryDirectory(dir="build/ane") as tmp:main(Path(tmp).resolve())
