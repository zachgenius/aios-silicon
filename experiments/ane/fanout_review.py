"""Independently check E197 drift, grouped dispatches and E199 pair arithmetic."""
from itertools import permutations
from statistics import median
import math
import sys
from ahead_review import check,read


def extract(lines,key):
    return [s.split() for s in lines if s.startswith(key+" ")]


def matrix(lines):
    q=extract(lines,"accuracy")
    hashes=extract(lines,"route")
    check([int(c[1]) for c in q]==[0,4,8,15,-15] and len(hashes)==5,"coverage")
    check(hashes[-1][3]==hashes[-2][3] and len(set(t[3] for t in hashes))==4,"independent scores")
    ok=[]
    for c,h in zip(q,hashes,strict=True):
        errors=[float(c[i]) for i in (3,5)]
        check(all(math.isfinite(e) and e>=0 for e in errors) and c[1]==h[1],"errors")
        check(int(h[5])==abs(int(h[1])) and c[9:11]==["64","74"],"coverage or IDs")
        passes=max(errors)<1e-4
        check(passes==bool(int(c[-1])),"incorrect eligibility")
        ok.append(passes)
    return ok


def branch(lines):
    scores=extract(lines,"pair")
    check([int(row[3]) for row in scores]==[0,15,16,16,16],"branch checks")
    good=all(0<=float(row[7])<1e-4 and row[-3:]==["64","of","64"] for row in scores)
    trials=extract(lines,"pair_ms")
    check(extract(lines,"isolation")[0][-1]==str(int(good)),"branch eligibility")
    if not good:
        check(not trials,"timed failed branch")
        print("Pair accuracy failed, timing withheld")
        return
    order=(0,15,16)
    rows=[(i,r) for i,seq in enumerate([order,*permutations(order)],-1) for r in seq]
    samples={r:[] for r in order}
    for t,(i,r) in zip(trials,rows,strict=True):
        check(list(map(int,t[1:3]))==[i,r],"unbalanced order")
        a,b,c,d,total=map(float,t[3:])
        check(0<a<b and 0<c<d and math.isfinite(total) and abs(b+d-total)<1e-5,"pair timing")
        if i>=0:samples[r].append(b+d)
    intervals=extract(lines,"prepared")
    check(len(intervals)==10,"branch events")
    for row in intervals:
        host,evaluate,overlap=map(float,row[-3:])
        check(row[1]=="3" and 0<=overlap<=evaluate<=host and math.isfinite(host),"interval")
    timed=intervals[-6:]
    print("measured ANE call overlap fraction",sum(float(t[-1]) for t in timed)/sum(float(t[-2]) for t in timed))
    for r in order:
        print("pair route",r,"median",median(samples[r]))
        if r!=16:
            d=[x-y for x,y in zip(samples[r],samples[16],strict=True)]
            print("savings vs",r,*[round(v,3) for v in d],"median",median(d),"wins",sum(v>0 for v in d))


def main():
    wide,narrow,pairs=map(read,sys.argv[1:])
    for key in ("requests","reference"):
        check(extract(wide,key)==extract(narrow,key) and len(extract(wide,key))==1,"inputs")
    check(extract(wide,"images")[0][1]==extract(narrow,"images")[0][1],"control")
    check(matrix(wide)==[True,True,True,False,False] and all(matrix(narrow)),"precision decision")
    print("PASS same inputs and GPU scores. Rejected wide 15-tile group, retained two products.")
    branch(pairs)
    print("PASS review")


if __name__=="__main__":
    main()
