"""E357. Replay agreement only up to the first correction. Never reuse a rejected suffix."""
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lens_validate import EXE,ROOT,FULL,check
from lens_time import SERIAL,FOUR


def replay(goal,pred):
    # Row j consumes goal[j-1]. Later forced rows simulate recursive
    # proposals exactly until the first mismatch. Row zero is prompt work.
    hist = [0]*4
    j = 1
    while len(goal)-j>=4:
        k = 1
        while k<4 and pred[j+k-1]==goal[j+k-1]:
            k+=1
        hist[k-1]+=1
        j+=k
    return hist,len(goal)-j


def oracle(c,mode):
    # Zero cost, future-informed schedule and depth selection. Include
    # history-only, then add unrestricted access to past greedy readouts.
    y,L = c["goal"],c["layers"]
    dp = [0]*(len(y)+1)
    for j in range(len(y)-1,0,-1):
        best = SERIAL+dp[j+1]
        choices = set(c["ids"]+y[:j])
        if mode=="past":
            choices.update(t for layer in L for t in layer[:j])
        for i in range(j,min(j+4,len(y))):
            best = min(best,FOUR+dp[i+1])
            if mode=="early":
                choices = {layer[i] for layer in L[:-1]}
            if y[i] not in choices:
                break
        dp[j]=best
    return dp[1]


def tests():
    for bits in product((0,1),repeat=8):
        gold = list(range(9))
        pred = [0]+[i if ok else -1 for i,ok in enumerate(bits,1)]
        hist,tail = replay(gold,pred)
        j=1
        expected = [0]*4
        while j+3<len(gold):
            # Include the correction when a proposed ID is wrong.
            matches = list(bits[j-1:j+2])+[0]
            n = matches.index(0)
            expected[n]+=1
            j+=n+1
        check((expected,len(gold)-j)==(hist,tail),"prefix accounting")
    c = dict(ids=[9],goal=list(range(9)),layers=[[9]*9,list(range(9))])
    check(oracle(c,"past")==8*SERIAL and oracle(c,"early")==8*SERIAL,"future leak")
    c["layers"][0] = c["goal"]
    check(oracle(c,"early")==2*FOUR and oracle(c,"past")==8*SERIAL,"exit indexing")
    print("PASS 256 acceptance patterns, 2 leakage controls")


def evaluate(cases):
    n = len(cases)*32
    novel = [(c,j) for c in cases for j in range(1,33)
             if c["goal"][j] not in c["ids"]+c["goal"][:j]]
    print("cases",[c["name"] for c in cases],"feedback rows",n,"novel",len(novel))
    for mode in ("history","past","early"):
        cost = sum(oracle(c,mode) for c in cases)
        print("oracle",mode,"zero-cost ratio",round(n*SERIAL/cost,4))
    stale = sum(any(r[j-1]==c["goal"][j] for r in c["layers"]) for c in cases for j in range(1,33))
    stale_new = sum(any(r[j-1]==c["goal"][j] for r in c["layers"]) for c,j in novel)
    print("any depth on previous completed row hits",stale,"novel hits",stale_new)
    print("depth, previous hits, current hits, current novel hits, groups committing 1/2/3/4,",
          "scalar tail, discarded, mean commit, free ratio, max proposal ms/group for 2x")
    for d in range(FULL+1):
        prev = hits = tail = 0
        hist = [0]*4
        for c in cases:
            y,p = c["goal"],c["layers"][d]
            prev += sum(a==b for a,b in zip(y[1:],p[:-1],strict=True))
            hits += sum(a==b for a,b in zip(y[1:],p[1:],strict=True))
            h,t = replay(y,p)
            hist = [a+b for a,b in zip(hist,h,strict=True)]
            tail += t
        new = sum(c["layers"][d][j]==c["goal"][j] for c,j in novel)
        groups = sum(hist)
        retained = sum(i*v for i,v in enumerate(hist,1))
        check(retained+tail==n and groups>0,"coverage")
        cost = groups*FOUR+tail*SERIAL
        print(d,prev,hits,new,*hist,tail,4*groups-retained,round(retained/groups,4),
              round(n*SERIAL/cost,4),round((n*SERIAL/2-cost)/groups/1e6,4))


def main():
    check(sys.flags.isolated and sys.flags.no_site,"isolated Python")
    tests()
    raw = (ROOT/"panel.json").read_bytes()
    panel = json.loads(raw)
    check(panel["host"]==sha256(EXE.read_bytes()).hexdigest(),"changed host")
    cases = panel["cases"]
    print("panel",sha256(raw).hexdigest(),"cost model ns",SERIAL,FOUR)
    check(len(cases)==10 and all(len(c["layers"])==FULL+1 and c["goal"]==c["layers"][-1] and
          all(len(r)==33 for r in c["layers"]) for c in cases),"panel")
    evaluate(cases[:8])
    evaluate(cases[8:])
    for c in cases:
        print("case",c["name"],"oracle history/past/early",*[round(32*SERIAL/oracle(c,m),4)
              for m in ("history","past","early")])
    print("PASS fixed trajectories, full depth is an answer-key control only")


if __name__=="__main__":
    main()
