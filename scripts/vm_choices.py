"""Independent enumeration and correctness panels for the assignment program."""
from dataclasses import dataclass, replace
from itertools import permutations
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import struct
import sys

BUILD = Path("build/vm")
VM = Path("experiments/vm")


def check(ok,message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


IMAGE = BUILD/"choose.rvm"
PAIRS = [4*i+j for i,j in permutations(range(4),2)]


def f32(x):
    return struct.unpack("<f",struct.pack("<f",float(x)))[0]


def bits(x):
    return struct.unpack("<I",struct.pack("<f",x))[0]


def rank(scores):
    return sorted(PAIRS,key=lambda p:-f32(scores[p//4]+scores[4+p%4]))


@dataclass(frozen=True)
class Job:
    ids: tuple
    costs: tuple
    cap: int
    prompts: tuple
    prior: tuple = (0,)*8
    allowance: int = 128

    def request(self):
        args = [self.allowance,*self.ids,*self.costs,self.cap,*map(bits,self.prior)]
        return "\t".join([" ".join(map(str,args)),*self.prompts])

    def allowed(self,p):
        return p in PAIRS and self.costs[p//4]+self.costs[p%4]<=self.cap

    def verify(self,row):
        status,steps,peak,backs,mask,work,n = map(int,row[2:9])
        visited = list(map(int,row[9:9+n]))
        values = list(map(f32,row[9+n:]))
        check(len(row)==9+n+8 and 1<=n<=13,"reply width")
        check(status==1 and 0<steps<=4096 and peak==1 and mask in range(4),"bad terminal state")
        check(len(values)==8 and all(map(math.isfinite,values)),"invalid scores")
        check(0<=work<=self.allowance and bool(work)==bool(mask),"work accounting")
        if self.allowance in (0,128):
            check(mask==(3 if self.allowance else 0),"incorrect model calls")
        for i in range(8):
            if not mask & (1<<(i//4)):
                check(values[i]==0,"stale score")
                values[i]=self.prior[i]
        order = rank(values)
        stop = next((i for i,p in enumerate(order) if self.allowed(p)),12)
        expected = order[:stop+1] if stop<12 else order+[16]
        check(visited==expected and backs==stop, f"search {visited} vs {expected}, restores {backs}")
        return visited


def run(jobs,mode="gpu"):
    from vm_study import invoke
    rows = invoke(IMAGE,[j.request() for j in jobs],mode,log=True)
    for job,row in zip(jobs,rows):
        job.verify(row)
    return rows


def check_program():
    base = Job((19212,22435,21430,45505),(1,2,3,4),5,
               ("To slice a crusty loaf, I would use a","To scoop up some broth, I would use a"))
    jobs = [base,replace(base,prompts=base.prompts[::-1]),replace(base,cap=7),
            replace(base,cap=0),replace(base,allowance=10),replace(base,allowance=11),
            replace(base,allowance=20),replace(base,allowance=21),base]
    rows = run(jobs,"check")
    check(rows[0][2:]==rows[-1][2:],"request reuse")
    check([tuple(map(int,r[6:8])) for r in rows]==[(3,21)]*4+[(2,10),(1,11),(1,11),(3,21),(3,21)],
          "unexpected slot or work")
    check(int(rows[0][5])>0 and rows[0][9]=="11" and rows[1][9]=="14","did not backtrack or reverse")
    for r in rows:
        print(",".join(r))
    # All ties, negative logits, a unique last cheap pair, unsigned boundaries and no solutions.
    jobs = [replace(base,costs=prices,cap=cap,prior=prior,allowance=0)
            for prices in ((1,2,3,4),(65535,65535,1,1),(1,1,1,1),(4294967295,)*4)
            for cap in (0,1,2,3,4,5,7,131070,4294967295)
            for prior in ((0,)*8,(-2,-2,-3,-4,-3,-1,-2,-1),(1,0,0,0,1,0,0,0))]
    controls = []
    for i in range(0,len(jobs),54):
        controls.extend(run(jobs[i:i+54],"check"))
    check(max(int(r[5]) for r in controls)==12,"missing exhaustion")
    print("E47 PASS paired",len(rows),"controls",len(controls),"max_steps",max(int(r[3]) for r in controls))


FIXTURES = {"ambiguity":("ambiguity","68302804d9dda78fd206d93833b2bbd7c636408131fef4f5a24904f1fe806848"),
            "pilot":("choices","dd6c8a130046519d8bba1a925c7f04d50af2186f7c968fc2bf24c48ca8e3e662"),
            "challenge":("challenge","4d290cd18c88e867501bdc823803563339445f4250169f5be1e785ea79180052")}


def vocabulary(path=Path("build/qwen/tokenizer.json")):
    check(digest(path)=="aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4","tokenizer")
    return json.loads(path.read_text())["model"]["vocab"]


def overlap(clue,descriptions):
    words = set(re.findall("[a-z]+",clue.lower()))
    return tuple(len(words.intersection(d.split())) for d in descriptions)


def panel(name):
    file,sha = FIXTURES[name]
    path = VM/"fixtures"/(file+".tsv")
    check(digest(path)==sha,"changed fixture")
    kits = [line.split("\t") for line in path.read_text().splitlines()]
    vocab = vocabulary()
    for g in range(len(kits)//4):
        kit = kits[g*4:g*4+4]
        ids = tuple(vocab["Ġ"+item[0]] for item in kit)
        prices = tuple(1+(g+i)%4 for i in range(4))
        desc = [k[1] for k in kit]
        for style in range(2):
            for i in range(4):
                j = (i+1)%4
                a,b = kit[i][2+style],kit[j][2+style]
                prior = overlap(a,desc)+overlap(b,desc)
                if name=="ambiguity":
                    check(not any(prior),"stress clue overlaps")
                job = Job(ids,prices,5,tuple("To "+c+", I would use a" for c in (a,b)),prior)
                yield job,4*i+j,style


def report(name,policy,cases,rows):
    check(len(cases)==len(rows),"incomplete panel")
    for subset in (0,1,None):
        total=admit=raw=legal=short=coverage=final=work=backs=0
        for i,((job,gold,style),row) in enumerate(zip(cases,rows)):
            check(row[:2]==["result",str(i)],"row identity")
            tried=job.verify(row)
            check(job.allowed(tried[-1]),"failed feasible case")
            if subset is not None and style!=subset:
                continue
            total+=1
            legal+=job.allowed(tried[0])
            coverage+=len(tried)<=3
            if job.allowed(gold):
                admit+=1
                raw+=tried[0]==gold
                short+=len(tried)<=3 and tried[-1]==gold
                final+=tried[-1]==gold
            work+=int(row[7])
            backs+=int(row[5])
        print(f"{name} {policy} style={subset} raw_feasible={legal}/{total} top3_feasible={coverage}/{total}"
              f" final_feasible={total}/{total} intent_raw/three/full={raw}/{short}/{final} of {admit}"
              f" restores={backs} forwards={work}")


def route(prior):
    for group in (prior[:4],prior[4:]):
        if not max(group) or group.count(max(group))!=1:
            return 128
    return 0


def policy_cases(cases,cap):
    return [(replace(job,allowance=route(job.prior) if cap is None else cap),gold,style)
            for job,gold,style in cases]


def study(name):
    cases = list(panel(name))
    print("fixture",*FIXTURES[name])
    saved = {}
    for policy,cap in (("symbolic",0),("partial",14),("neural",128),("routed",None)):
        subset = policy_cases(cases,cap)
        rows = run([job for job,_,_ in subset])
        if cap is None:
            for i,(job,_,_) in enumerate(subset):
                check(rows[i][2:]==saved[job.allowance][i][2:],"routing changed result")
        else:
            saved[cap]=rows
        for row in rows:
            print(policy,",".join(row))
        report(name,policy,subset,rows)


if __name__=="__main__":
    print("choose",digest(IMAGE))
    if sys.argv[1:]==["search"]:
        check_program()
    elif len(sys.argv)==2 and sys.argv[1] in FIXTURES:
        study(sys.argv[1])
    else:
        raise SystemExit("expected search, pilot, challenge or ambiguity")
