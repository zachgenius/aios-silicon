"""Offline E252–266 checks on the reviewed traces. No device or weights needed."""
import re
from pathlib import Path
from statistics import median

def check(condition,label):
    if not condition:raise ValueError(label)

def log(key):
    s=Path(f"results/2026-12-24-e{key}.txt").read_text()
    check("Clean working tree" in s and s.rstrip().endswith("Suite exit=0") and "PASS " in s,key)
    print(key,s.splitlines()[1])
    return s

def mem(s):
    return [tuple(map(int,x)) for x in re.findall(
        r"^bytes buffers=(\d+) cache=(\d+) metal=(\d+) rss_peak=(\d+) footprint=(\d+) peak_footprint=(\d+)",s,re.M)]

def review():
    gate=log("252-255-check")
    check(sum(map(int,re.findall("exact score rows (\\d+)",gate)))==810,"scores")
    expansion=log("257-expansion")
    binary=re.search("branch binary (\\w+)",gate)[1]
    check(expansion.count(binary)==4,"different binaries")
    memory=log("257-memory")
    check(re.findall(r"history (\w+)",expansion)==re.findall(r"history (\w+)",memory),"memory run histories")
    for b,values in zip((1,2,4,8),mem(memory),strict=True):
        check(values[1]==(4096+8*b)*229376 and values[5]>=values[4]>0,"cache footprint")
        print("branches",b,"tracked, KV, Metal, peak RSS, footprint, peak footprint MiB",
              *(round(x/2**20,2) for x in values))
        if b==1:continue
        runs={}
        for line in expansion.splitlines():
            if line.startswith(f"trial 4096 {b} 8 "):
                m,j,x,*_=line.split()[4:]
                check((m,j) not in runs and float(x)>0,"time")
                runs[m,j]=float(x)
        check(len(runs)==18,"trials")
        serial,independent,paired=[[runs[str(m),str(j)] for j in range(6)] for m in range(3)]
        print("ms",*map(median,(serial,independent,paired)),
              "paired speedups",*(round(median(x/y for x,y in zip(row,paired)),4) for row in (serial,independent)))
    verify=log("256-verify")
    for task in ("question","repeat"):
        check(f"exact {task} 32 scores x 3" in verify,"scores")
        for m in (0,4,8):
            jobs,work,guesses,hits=map(int,re.search(
                f"summary {task} {m} submits rows offered accepted "+r"(\d+) (\d+) (\d+) (\d+)",verify).groups())
            if m:check(jobs+hits==32 and jobs+guesses==work<=64,"verification budget")
            row=[float(x) for x in re.findall(f"^trial {task} "+r"\d+ "+str(m)+r" ([\d.]+)",verify,re.M)]
            check(len(row)==6,"trial count")
            print(task,m,"decode ms",round(median(row),3),"accepted",hits,"of",guesses)
    for qkey,tkey in (("258-261-quality","262-time"),("263-quality","264-time")):
        q,t=log(qkey),log(tkey)
        check(re.search(r"summary binary (\w+)",q)[1] in t,"timed image")
        if qkey.startswith("263"):
            check(q.count("reader ")==t.count("reader ")==3,"compiled readers")
            print("Readers built separately. Use interleaved panel for controlled timing.")
        print(*[x for x in q.splitlines() if x.startswith(("held ","precision "))],sep="\n")
        times={}
        for m,x in re.findall(r"^sample (\w+) \d+ ([\d.]+)",t,re.M):
            times.setdefault(m,[]).append(float(x))
        configs=re.findall(r"^time (\w+) (\d+) ",t,re.M)
        check(len(configs)==2*len(times),"reversed order")
        for name,x in times.items():
            check(len(x)==12 and min(x)>0,"timing")
            measurements=[(int(size),rec) for (mode,size),rec in zip(configs,mem(t)[1:],strict=True) if mode==name]
            check(len(measurements)==2 and all(rec[1]==size+64*229376 for size,rec in measurements),"length")
            print(name,"image MiB",measurements[0][0]//2**20,
                  "max measured peak footprint MiB",round(max(rec[-1] for _,rec in measurements)/2**20,2),
                  "tokens/s",round(32000/median(x),2))
    oracle=log("265-oracle")
    check(oracle.count("exact represented values")==3,"reader controls")
    panel=log("266-panel")
    for name in ("half","int8","int4"):
        same=re.search("exact represented values "+name+r" 4 (\w+)",oracle)[1]
        check(same in panel,"represented values")
    rows={name:[] for name in range(3)}
    for j,m,x in re.findall(r"^pair (\d+) (\d+) ([\d.]+)",panel,re.M):
        a=rows[int(m)]
        check(len(a)==int(j) and 0<float(x)<float("inf"),"interleaving")
        a.append(float(x))
    for name,a in zip(("full","half","int8"),rows.values(),strict=True):
        check(len(a)==10,"timing pairs")
        baseline=rows[0]
        print("paired",name,"tokens/s",round(32000/median(a),2),
              "wins",sum(x<y for x,y in zip(a,baseline)),
              "speedup",round(median(y/x for x,y in zip(a,baseline)),4))
    print("PASS replayed A and B controls, memory and timing")

if __name__=="__main__":review()
