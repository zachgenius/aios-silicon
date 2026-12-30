"""E321. Independently replay E256 offers from committed IDs, then screen the timings."""
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
import math
import sys
import numpy as np
from continuation import fixtures, cases, digest, record, check
from wide_review import read, show

MODES = (0,4,8,12,14,18)
ROOT = Path("results/2026-12-25-e319-native.txt")
GROUP = Path("results/2026-12-25-e320-group.txt")


def predict(history,limit):
    for n in range(min(8,len(history)-1),1,-1):
        for end in range(len(history)-1,n-1,-1):
            if history[end-n:end]==history[-n:]:
                return history[end:end+limit]
    return []


def replay(ids,tokens,mode,*,uncapped=False):
    check(mode in MODES and 1<len(tokens)<=64,"policy or length")
    steps = len(tokens)-1
    if mode==0:
        return (1,steps,0,0)
    history = ids+tokens[:1]
    done = used = jobs = kept = 0
    while done<steps:
        remaining = steps-done
        ask = min(mode%10-1,remaining-1)
        if mode>10:
            proposed = tokens[done+1:done+1+ask]
        else:
            proposed = predict(history,ask if uncapped else min(ask,64-used-remaining))
        jobs += 1
        used += 1+len(proposed)
        count = 0
        for guess in proposed:
            if guess!=tokens[done+1+count]:
                break
            count += 1
        kept += count
        history.extend(tokens[done+1:done+2+count])
        done += count+1
        if not uncapped:
            check(used+steps-done<=64,"row cap")
    return jobs,used,used-jobs,kept


def identity(rows):
    worker, = [p[2:4] for p in rows if p[:2]==["image","wide"]]
    check(worker==["3f141618a6bac419de2b1ff18952c444db18deeb5efad79b5d4eff8aeba4cadc",
                   "8e6cd5257cf4b9d670cc1f08a0adcc2b2db28e33ead8c0caa6c616168f86af2f"],"image")
    peaks = [float(p[-1]) for p in rows if p[:2]==["peak","sampled"]]
    check(len(peaks)==1 and 0<=peaks[0]<16,"load guard")
    check(any(p[:4]==["GPU","Apple","M3","Max"] and "paired=1" in p for p in rows),"placement")
    check(sum(p[0]=="PASS" for p in rows)==1,"panel incomplete")


def native(rows,data):
    identity(rows)
    gates,answers,clock = {},{},{}
    order = defaultdict(list)
    for p in rows:
        if p[0]=="gate":
            name,k = p[1],int(p[2])
            check(name not in gates and k==(32 if name=="control" else 64)
                  and digest(record(data[name],k))==p[3] and
                  int(p[5])==(len(data[name])+k-1)*229376,"gate")
            gates[name] = p[4],p[6]
        elif p[0]=="tokens":
            name = p[1]
            seq = list(map(int,p[2:]))
            check(name not in answers and len(seq)==(32 if name=="control" else 64)
                  and all(0<=i<151936 for i in seq),"token coverage")
            answers[name] = seq
        elif p[0]=="trial":
            j,name,k,cmd = int(p[1]),p[2],int(p[3]),int(p[4])
            key = name,k
            first,decode,wall,fg,dg = map(float,p[5:10])
            check(key in cases(data) and j in range(-1,6) and (key,j) not in clock,"trial")
            check(cmd==(2 if len(data[name])==256 else 9) and 0<fg<=first<1550
                  and 0<dg<=decode+.2 and 0<decode<13.25*(k-1) and first+decode<=wall+.2
                  and math.isfinite(wall),"native times")
            check(p[10]==digest(np.array(answers[name][:k],"<u4").tobytes()),"history")
            order[j].append(key)
            clock[key,j] = first,decode,wall
    check(set(gates)==set(answers)==set(data),"native cases")
    check(gates["control"]==("da46e010201fcbc4176d954988b48e2e28c75b51a18831a2320a9de08c6d0ee3",
                             "ef11e75db0223274311541d7b1d3f692d8a7dbcc3e63c64b910e6611d6c5ea45"),"E311")
    for r in range(-1,6):
        check(set(order[r])==set(cases(data)),"native coverage")
        if r>0 and r%2:
            check(order[r]==order[r-1][::-1],"order")
    return answers,gates,clock


def grouped(rows,data,answers,gates):
    identity(rows)
    timing,seen,proof = {},set(),set()
    order = defaultdict(list)
    work = {}
    for p in rows:
        if p[0] not in ("fixture","exact","feedback"):
            continue
        name,k = p[1],int(p[2])
        key = name,k
        check(key in cases(data),"fixture name")
        if p[0]=="fixture":
            check(key not in seen and p[3]==digest(record(data[name],k)) and
                  p[6]==digest(np.array(answers[name][:k],"<u4").tobytes()),"cross-worker history")
            if k==len(answers[name]):
                check(gates[name]==(p[4],p[5]),"score or state drift")
            seen.add(key)
        elif p[0]=="exact":
            check(key in seen and key not in proof and p[3:6]==["six","schedules",str(6*(k-1))],"score checks")
            proof.add(key)
        else:
            r,m = map(int,p[3:5])
            wall,gpu = map(float,p[5:7])
            check(key in proof and -1<=r<4 and (key,r,m) not in timing and
                  0<gpu<=wall<20*(k-1),"timing")
            if (key,m) not in work:
                work[key,m] = replay(data[name],answers[name][:k],m)
            check(tuple(map(int,p[7:]))==work[key,m],"causal work")
            order[key,r].append(m)
            timing[key,r,m] = wall
    for key in cases(data):
        for r in range(-1,4):
            check(set(order[key,r])==set(MODES),"mode coverage")
            if r in (1,3):
                check(order[key,r]==order[key,r-1][::-1],"mode order")
    return timing


def review(primary,secondary):
    data = fixtures()
    answers,gates,clock = native(read(primary),data)
    times = grouped(read(secondary),data,answers,gates)
    for key in cases(data):
        name,k = key
        first,decode,wall = map(mean,zip(*(clock[key,r] for r in range(6))))
        common = wall-decode
        first_series = [clock[key,j][0] for j in range(6)]
        show("first selection range ms",min(first_series),max(first_series))
        show("native",name,k,"mean first feedback wall",first,decode,wall,"tok/s",1000*(k-1)/decode,
             "free feedback ratio",wall/common,"feedback ms available at 2x",wall/2-common)
        means = {}
        for m in MODES:
            samples = [times[key,r,m] for r in range(4)]
            jobs,used,offers,kept = replay(data[name],answers[name][:k],m)
            means[m] = mean(samples)
            ratios = [times[key,r,0]/x for r,x in enumerate(samples)]
            combined = [(common+times[key,r,0])/(common+x) for r,x in enumerate(samples)]
            show("mode",m,"jobs rows offered accepted rejected",jobs,used,offers,kept,offers-kept,
                 "feedback ms mean median",means[m],median(samples),"paired median ratio",median(ratios),
                 "wins",sum(x>1 for x in ratios),"estimated wall",common+means[m],
                 "vs native",wall/(common+means[m]),"paired with same prompt",median(combined))
            if k==64 and m in (4,8):
                show("offline no reserve",name,m,"jobs rows offered accepted",
                     *replay(data[name],answers[name][:k],m,uncapped=True))
        show("serial feedback vs native ratio",means[0]/decode)
        real = min((4,8),key=means.get)
        ideal = min((12,14,18),key=means.get)
        show("screen",name,k,"best grouped",real,"best known",ideal,
             "estimated ratio vs faster native or grouped",
             (common+min(decode,means[real]))/(common+means[ideal]))
    print("PASS all trial orders, clocks, cross-worker histories, full row gates and independent offer replay")


if __name__=="__main__":
    if len(sys.argv)==1:
        check(digest(ROOT.read_bytes())=="b5bcd12b7d7dde2a39640a0a6a5f250455ae98607bf41c2cc7e0b8e3de40f17b"
              and digest(GROUP.read_bytes())=="07e68dd8ed46f4ccb2bd53eceb6f6f8aa3da149da3882a6bf98c79b77e288ca5",
              "retained traces changed")
        review(ROOT,GROUP)
    else:
        review(*map(Path,sys.argv[1:]))
