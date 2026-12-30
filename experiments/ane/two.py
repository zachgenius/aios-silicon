"""E218. Compare single-guess verification against ordinary GPU feedback."""
from panel import read
from learned import prepare,check,trim
from proposal import (Path,snapshot,ENV,require,tempfile,subprocess,reference,
                      request,unpack,np,digest,prompt,Tokenizer)
import time

NEW="""When I divide a ribbon 72 cm long into nine equal pieces, each piece measures
Which planet is famous for its rings?
The dog barked twice and ran toward the wooden gate. Behind it,
How much time elapses between 10:15 in the morning and 1:40 in the afternoon?
If only some birds can swim, does it follow that every bird can swim?
In Python, the function used to obtain the length of a string is
The bicycle tire went flat on my way home. What tools would I use to fix it?
Explain why the sky looks different at sunset.
Write a two-line note thanking a neighbor for feeding the cat.
A vowel appears at the beginning of which of these words, train or orange?
请写出三个含有月字的成语。
A rectangle has a perimeter of 50 cm and one side of length 8 cm. Its other side is
Why do some plants lose their leaves in winter?
The chef set the timer for half an hour at 6:45. The timer will ring at
An octagon is a polygon with
How does a binary tree differ from a linked list?
After checking the address a third time, she rang the doorbell and
What comes next in the sequence 4, 9, 16, 25, 36?
Suppose all boats in the harbor are painted green. A red boat sails past. Can it be one of those boats?
Give me two ways to keep track of library due dates.
In a spreadsheet, how would I find the largest value in a column?
The simplest way to separate sand from water is
¿Para qué sirve un termómetro?
Can you suggest a friendly opening sentence for a letter to a pen pal?""".splitlines()

def panel(root):
    tok=Tokenizer.from_file("models/qwen3/tokenizer.json")
    a,*_=prepare(root,2)
    inputs=[tok.encode(s).ids for s in NEW]+[a,prompt(4096)]
    k=13
    gold=reference([(s,k) for s in inputs])
    require(all(trim(row)==row for row in gold),"early stop")
    print("inputs",digest(repr(inputs).encode()),"target",digest(repr(gold).encode()))
    results={}
    for block in range(2):
        snapshot()
        jobs=[]
        with (root/"log").open("wb") as f,subprocess.Popen([root/"probe","generate"],env=ENV,
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=f) as p:
            def run(i,r,save=True):
                start=time.monotonic()
                out=read(p,request(inputs[i],k,r))
                elapsed=1000*(time.monotonic()-start)
                ids,v=unpack(out,inputs[i],k)
                require(ids==gold[i],"target")
                row=[elapsed,v[2]-v[1]]
                jobs.append((r,row))
                if save:results.setdefault((i,r),[]).append(row)
            try:
                run(25,0,False)
                for r in (7,8):run(24,r,False)
                for i in range(block*12,block*12+12):
                    for r in ((0,7,8),(7,8,0),(8,0,7),(8,7,0),(0,8,7),(7,0,8))[i%6]:run(i,r)
                # Perfect proposals on deliberately familiar text. Same GPU verifier.
                for order in ((0,2,6),(6,2,0)):
                    for i in (24,25):
                        for r in order:run(i,r)
                p.stdin.close()
                require(p.wait(timeout=10)==0 and len(jobs)<=64,"worker")
            except BaseException:
                p.stdin.close()
                try:p.wait(timeout=5)
                except subprocess.TimeoutExpired:p.kill()
                print((root/"log").read_text()[-800:])
                raise
        lines=(root/"log").read_text().splitlines()
        stats=[s.split() for s in lines if s.startswith("draft ")]
        clocks=[float(s.split()[1]) for s in lines if s.startswith("verify_ms ")]
        for (r,row),s,ms in zip([t for t in jobs if t[0]],stats,clocks,strict=True):
            mode,count,offers,accepted,work,backs=map(int,s[1:7])
            require(mode==r and count==offers==accepted+backs and work==2*count and
                    0<=k-1-count-accepted<=1 and ms>0,"work")
            row.extend((count,accepted,ms,float(s[7])))
    for label,indices,routes in (("fresh",range(24),(0,7,8)),("cycle",[24],(0,2,6)),("4K",[25],(0,2,6))):
        for r in routes:
            t=np.asarray([v for i in indices for v in results[i,r]])
            require(np.isfinite(t).all(),"times")
            for v in t:print("trial",label,r,*v)
            if r==0:
                base=t
                single=t[:,1].mean()/(k-1)
            print(label,r,"post-first tok/s",1000*(k-1)/t[:,1].mean(),
                  "median wall",np.median(t[:,0]),"decode wins",sum(t[:,1]<base[:,1]),"of",len(t))
            if r:
                groups,accepted,verify,proposal=t[:,2:].sum(0)
                print("accept",int(accepted),"of",int(groups),"GPU-only ms/token",single,
                      "verification and draft ms/group",verify/groups,proposal/groups,
                      "required acceptance",(verify+proposal)/groups/single-1,
                      "without proposal cost",verify/groups/single-1)
    snapshot()
    print("PASS paired token equality",sum(map(len,results.values())))

if __name__=="__main__":
    require(ENV.get("WITH_ANE")=="1","opt in")
    snapshot()
    for fn in (lambda root:check(root,2),panel):
        with tempfile.TemporaryDirectory(dir="build/ane") as tmp:fn(Path(tmp).resolve())
