"""Reconstruct E403 from the check and timing traces, without weights or a GPU."""
from math import isfinite
from pathlib import Path
from statistics import median
import ast
import json
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from peer_schedule import SINGLE,GROUP,FORKS,SHAPES,schedule


def audit(kind,rows):
    if [tuple(x[:3]) for x in rows]!=list(schedule(kind)):
        raise ValueError("schedule")
    result={}
    for r,i,m,t in rows:
        if len(t)!=(5 if kind=="single" else 3) or not all(isfinite(x) and x>=0 for x in t) or min(t[:3])<=0:
            raise ValueError("duration")
        if t[1]>t[0]+0.001 or (m in GROUP[1:] and t[2]>t[1]):
            raise ValueError("timing boundaries")
        result[r,i,m]=t
    return result


def summary(name,values):
    if not values or any(v<=0 for row in values for v in row):
        raise ValueError("empty or negative measurement")
    cols=list(zip(*values,strict=True))
    print(name,"n",len(values),"ms",*(round(median(c),4) for c in cols),
          "AIOS/peer",*(round(median(a/b for a,b in zip(cols[0],c)),4) for c in cols[1:]),
          "AIOS wins",*(sum(a<b for a,b in zip(cols[0],c)) for c in cols[1:]))


def report(kind,times,exact):
    modes=SINGLE if kind=="single" else GROUP
    print(kind,*modes)
    for index,boundary in enumerate(("client","native")):
        def measure(label,ids,extra=0):
            def cost(r,j,m):
                t=times[r,j,m][index]
                return (t-times[r,j-2,m][index])/extra if extra else t
            values=[[cost(r,j,m) for m in modes] for j in ids
                    for r in range(4 if kind=="single" else 6)]
            summary(boundary+" "+label,values)
        if kind=="depth":
            for j in range(3):
                levels=int(FORKS[j].split("/")[2])
                ids=(j,j+4)
                measure(FORKS[j]+" first-level",tuple(i+8 for i in ids))
                measure(FORKS[j]+" full",ids)
                delta=[[(times[r,i,m][index]-times[r,i+8,m][index])/(levels-1)
                        for m in GROUP] for i in ids for r in range(6)]
                summary(boundary+" "+FORKS[j]+" per-extra-level",delta)
        elif kind=="group":
            for j,name in enumerate(FORKS):
                measure(name,(j,j+4))
        else:
            for j,name in enumerate(SHAPES):
                measure(name,(2*j,2*j+1))
            measure("held",range(10,18))
            for j,n in ((2,58),(6,32)):
                measure("extra"+str(n),(j,j+1),n)
                keep=[i for i in (j,j+1) if i in exact]
                if keep:
                    measure("same-output-extra"+str(n),keep,n)
            held=[i for i in range(10,18) if i in exact]
            if held:
                measure("same-output-held",held)


def accounting(kind,t):
    jobs={"single":[41,41],"group":[26,26],"depth":[26,52]}[kind]
    actual=re.findall(r"jobs=(\d+) submissions=(\d+) waits=(\d+)",t)
    if actual!=[(str(n),)*3 for n in jobs]:
        raise ValueError("worker counts")
    if kind!="single":
        branches=list(map(int,re.findall(r" branches=(\d+) backup=0",t)))
        if branches!=([104,208] if kind=="group" else [208,208]):
            raise ValueError("branch counts")


def read(path):
    t=Path(path).read_text()
    if "Clean working tree" not in t or not t.rstrip().endswith("Suite exit=0"):
        raise ValueError("unclean or incomplete trace")
    return t


def replay(check_path,single_path,group_path,depth_path=None):
    check=read(check_path)
    panel,=re.findall(r"^PASS panel ([a-f0-9]{64})$",check,re.M)
    for m in GROUP:
        for s in (f"fork {m} ordered sets 8 /8 common roots 48 exact suffix 48 /48",
                  f"independent replay {m} 48 /48",f"single {m} prefixes "):
            if s not in check:
                raise ValueError("trajectory check")
        if not re.search("^single "+m+" .*exact 18 /18 held 8 /8$",check,re.M):
            raise ValueError("single mismatch")
    lengths,=re.findall(r"^single mlx prefixes (\[.*?\]) exact",check,re.M)
    limits=[1,1,59,59,1,1,33,33,1,1]+[33]*8
    exact=[i for i,(n,k) in enumerate(zip(ast.literal_eval(lengths),limits,strict=True)) if n==k]
    print("MLX matching indices",exact)
    trials={}
    for kind,path in (("single",single_path),("group",group_path),("depth",depth_path)):
        if path is None:
            continue
        t=read(path)
        rows=[json.loads(s[7:]) for s in t.splitlines() if s.startswith("sample ")]
        if f"panel {kind} {panel}\n" not in t or f"PASS {kind} {len(rows)} timed requests" not in t:
            raise ValueError("panel identity or count")
        accounting(kind,t)
        trials[kind]=audit(kind,rows)
        report(kind,trials[kind],exact)
    # Separate sessions. This is a scale check, not a per-kernel timing.
    for m in GROUP:
        prompt=median(trials["single"][r,i,m][0] for i in (4,5) for r in range(4))
        full=median(trials["group"][r,i,m][0] for i in (0,4) for r in range(6))
        print("32/8/4 less 32+1",m,"difference of client medians ms",round(full-prompt,4))
    print("PASS paired replay")


if __name__=="__main__":
    replay(*sys.argv[1:])
