"""E354. Can any history-only copier meet the feedback screen at E352 costs?"""
from itertools import product
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from verify_check import ROOT,EXE,check

# E352 measured medians in ns. Use integer costs and allow free switching.
SERIAL = 8588650
FOUR = 13842050


def optimum(prefix,y):
    # Best possible schedule with knowledge of the future. A proposed
    # token can be copied from ANY committed position, in any order.
    # The first unseen ID can only be supplied by the target itself.
    n = len(y)
    best = [(0,"")]*(n+1)
    for i in reversed(range(n)):
        best[i] = SERIAL+best[i+1][0],"s"+best[i+1][1]
        known = set(prefix+y[:i])
        for j in range(i,min(n,i+4)):
            # Even permit short groups at the tail, at the same cost.
            best[i] = min(best[i],(FOUR+best[j+1][0],str(j-i+1)+best[j+1][1]))
            if y[j] not in known:
                break
    return best[0]


def tests():
    # Enumerate all legal guesses on tiny sequences, with a nonmatching
    # placeholder to force early correction.
    for y in map(list,product(range(3),repeat=5)):
        @lru_cache(None)
        def brute(i):
            if i==len(y):
                return 0
            cost = SERIAL+brute(i+1)
            for guess in product(set([0,-1]+y[:i]),repeat=3):
                k=1
                while k<4 and i+k<len(y) and guess[k-1]==y[i+k-1]:
                    k+=1
                cost = min(cost,FOUR+brute(i+k))
            return cost
        check(optimum([0],y)[0]==brute(0),"copy oracle")
    check(optimum([1],[1]*8)==(2*FOUR,"44"),"all copies")
    check(optimum([1],list(range(2,10)))==(8*SERIAL,"s"*8),"all new")
    print("PASS 243 exhaustive short histories plus periodic and novel controls")


if __name__=="__main__":
    tests()
    raw = (ROOT/"fresh.json").read_bytes()
    panel = json.loads(raw)
    check(panel["host"]==sha256(EXE.read_bytes()).hexdigest() and len(panel["cases"])==6,"panel")
    print("offline cost model only",sha256(raw).hexdigest(),"ns serial/group",SERIAL,FOUR)
    for c in panel["cases"]:
        prefix,y = c["ids"]+c["gold"][:1],c["gold"][1:]
        check(len(y)==32,"feedback length")
        ns,path = optimum(prefix,y)
        unseen = sum(v not in prefix+y[:i] for i,v in enumerate(y))
        print(c["name"],"novel",unseen,"optimal",path,"cost ms",ns/1e6,"ratio",round(len(y)*SERIAL/ns,4))
