"""Summarize the two orders only after the complete segment passes."""
import math
from statistics import median
import subprocess
from transfer import snapshot, fixture, require

fixture()
snapshot()
p=subprocess.run(["build/ane/segment","--measure"],stdout=subprocess.PIPE,text=True,check=True)
print(p.stdout,end="")
snapshot()
lines=p.stdout.splitlines()
require(lines[-1]=="E58 timing PASS","segment checks")
rows=[s.split() for s in lines if s.startswith("segment ")]
require(len(rows)==60,"incomplete")
for i,name in enumerate(("tile","hybrid","hybrid","tile")):
    group=rows[15*i:15*(i+1)]
    values=[]
    for t,row in enumerate(group):
        require(row[:4]==["segment",str(i+1),name,str(t)] and len(row)==5,"order")
        value=float(row[-1])
        require(math.isfinite(value) and value>0,"time")
        values.append(value)
    print("group",i+1,name,"us median",median(values),"min",min(values),"max",max(values))
