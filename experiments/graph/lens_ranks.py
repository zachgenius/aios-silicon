"""E359. Bound proposals drawn from the last completed row's native vocabulary."""
from hashlib import sha256
import json
from pathlib import Path
import struct
import subprocess

import numpy as np

from hybrid_profile import PLAN
from lens_validate import ROOT,EXE,check
from lens_time import SERIAL,FOUR

K = (1,4,8,16,32,64,128,256)


def observe(c):
    meta = json.loads((PLAN/"resident.json").read_text())
    fields = [v for v in meta["outputs"] if not v["state"]]
    check(fields[0]["dtype"]=="float32" and fields[0]["shape"][:2]==[1,1],"vocabulary")
    stride = sum(v["bytes"] for v in fields)
    x,y = c["ids"],c["goal"]
    words = x+y[:-1]
    check(len(words)<=64 and len(y)==33,"capacity")
    wire = b"".join(struct.pack("<IIq",0,int(i==0),v) for i,v in enumerate(words))
    p = subprocess.run([PLAN/"resident","run"],input=wire,cwd="/",capture_output=True,timeout=120)
    check(p.returncode==0 and len(p.stdout)==stride*len(words) and
          f"commands={len(words)} waits={len(words)} state_readback=0" in p.stderr.decode(),"resident scores")
    raw = np.ndarray((len(words),fields[0]["shape"][-1]),dtype="<f4",buffer=p.stdout,strides=(stride,4))
    scores = raw[len(x)-1:]
    check(np.isfinite(scores).all() and scores.argmax(1).tolist()==y,"target mismatch")
    return ranks(x,y,scores)


def ranks(x,y,scores):
    # The row predicting y[j-1] is available when y[j-1] is confirmed.
    # Give every tie at a cutoff the benefit of inclusion.
    table = []
    for j in range(1,len(y)):
        score = scores[j-1]
        seen = set(x+y[:j])
        row = []
        for v in y[j:j+3]:
            row.append((1+int(np.count_nonzero(score>score[v])),v in seen))
        table.append(row)
    return table


def optimum(table,k,history):
    n = len(table)
    dp = [0]*(n+1)
    for i in reversed(range(n)):
        dp[i] = SERIAL+dp[i+1]
        # Optimistic even on a short tail. One correction/bonus is free.
        for j in range(i,min(i+4,n)):
            dp[i] = min(dp[i],FOUR+dp[j+1])
            if j-i<3:
                rank,known = table[i][j-i]
                if rank>k and not (history and known):
                    break
    return dp[0]


def threshold(tables,history):
    # Cost is monotone in shortlist size. Search distinct rank boundaries
    # so the result is the minimum score rank including any ties.
    candidates = sorted({0}|{rank for table in tables for row in table for rank,_ in row})
    budget = SERIAL*sum(map(len,tables))//2
    def cost(k):
        return sum(optimum(t,k,history) for t in tables)
    lo,hi = 0,len(candidates)-1
    while lo<hi:
        mid = (lo+hi)//2
        if cost(candidates[mid])<=budget:
            hi=mid
        else:
            lo=mid+1
    k = candidates[lo]
    check(cost(k)<=budget and (k==0 or cost(k-1)>budget),"shortlist threshold")
    return k,cost(k)/1e6,(budget-cost(k))/1e6


def main():
    scores = np.eye(9)
    toy = ranks([],list(range(9)),scores)
    check(toy[0]==[(2,False)]*3 and optimum(toy,1,True)==8*SERIAL,"no lookahead")
    check(optimum(toy,2,False)==2*FOUR,"tie inclusion")
    check(threshold([toy],False)[0]==2,"rank threshold")
    toy = ranks([1,2,3,4],list(range(9)),scores)
    check(optimum(toy,1,True)==FOUR+4*SERIAL,"history and correction")
    data = (ROOT/"panel.json").read_bytes()
    panel = json.loads(data)
    check(panel["host"]==sha256(EXE.read_bytes()).hexdigest() and len(panel["cases"])==10,"panel")
    print("resident",sha256((PLAN/"resident").read_bytes()).hexdigest(),"panel",sha256(data).hexdigest())
    tables = []
    for c in panel["cases"]:
        t = observe(c)
        tables.append(t)
        print(c["name"],"next-ID ranks",[r[0][0] for r in t])
    for label,batch in [("varied",tables[:8]),("repeated",tables[8:])]:
        first = [row[0] for t in batch for row in t]
        print(label,len(first),"novel",sum(not known for _,known in first))
        for history in (False,True):
            print("minimum rank for 2x, ideal cost ms, total remaining ms, history",history,*threshold(batch,history))
        for k in K:
            values = [round(SERIAL*len(first)/sum(optimum(t,k,h) for t in batch),4) for h in (False,True)]
            print("K",k,"hits",sum(r<=k for r,_ in first),"novel",sum(r<=k and not s for r,s in first),
                  "ideal ratio shortlist / with history",*values)
    print("PASS native scores for 330 IDs, row alignment, tie and history guards. No timing or real proposal implied.")


if __name__=="__main__":
    main()
