"""E308. Match Metal System Trace compute bursts to the benchmark's resident requests."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import re
import shlex
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET


def require(ok,what):
    if not ok:raise ValueError(what)


matched="--matched" in sys.argv


def capture():
    path=Path(tempfile.mkdtemp(prefix="operating-",dir="build/pair")).resolve()
    print("local capture",path)
    launch=path/"run"
    launch.write_text("#!/bin/bash\nset -eu\ncd "+shlex.quote(str(Path.cwd()))+
                      "\nexport WIDE_TRACE=1\nexec "+shlex.quote(sys.executable)+
                      " -B -u experiments/isa/meter_guard.py "+("matched_time" if matched else "wide_time")+"\n")
    launch.chmod(0o700)
    trace=path/"panel.trace"
    def xc(*args):
        p=subprocess.run(["xcrun","xctrace",*args],capture_output=True,text=True,timeout=480)
        if p.returncode:raise RuntimeError((p.stdout+p.stderr)[-800:])
    xc("record","--no-prompt","--template","Metal System Trace","--output",trace,
       "--target-stdout",path/"workers.txt","--time-limit","110s","--launch","--",launch)
    log=(path/"workers.txt").read_text()
    if "PASS matched" not in log:raise RuntimeError(log[-1000:])
    for schema,file in [("metal-gpu-intervals","gpu.xml"),("gpu-performance-device-state-intervals","state.xml")]:
        xc("export","--input",trace,"--xpath",f'/trace-toc/run/data/table[@schema="{schema}"]',
           "--output",path/file)
    return path


def table(path):
    refs={}
    labels=[]
    for _,node in ET.iterparse(path):
        if node.get("id"):refs[node.get("id")]=(node.text,node.get("fmt"))
        if node.tag=="schema":
            labels=[n.findtext("mnemonic") for n in node.findall("col")]
        if node.tag!="row":continue
        values={}
        for name,item in zip(labels,node,strict=True):
            values[name]=refs[item.get("ref")] if item.get("ref") else (item.text,item.get("fmt"))
        yield values
        node.clear()


def match(path):
    # Export only benchmark statistics. Keep other process data and XML local.
    log=(path/"workers.txt").read_text().splitlines()
    require(any(line.startswith("PASS matched") for line in log),"workload failed")
    pid={}
    requests=defaultdict(list)
    for line in log:
        p=line.split()
        if not p:continue
        if p[0]=="worker":pid[int(p[3])]=p[1]
        if p[0]=="trial" and int(p[1])>=0:
            requests[p[2]].append((int(p[1]),float(p[5]),int(p[-1]),float(p[4])))
        if p[0] in ("fixture","worker","trial","profile","image","PASS","greedy","peak","libpair.dylib",
                    "libggml-metal.so","version:","BF16","default"):print(line)
    require(len(pid)==(6 if matched else 5) and set(pid.values())==set(requests),"workers")
    active=defaultdict(list)
    for row in table(path/"gpu.xml"):
        if row["channel-name"][1]!="Compute" or row["state"][1]!="Active" or row["event-depth"][0]!="0":continue
        proc=re.search(r"\((\d+)\)$",row["process"][1] or "")
        if not proc or int(proc[1]) not in pid:continue
        a=int(row["start"][0])
        active[pid[int(proc[1])]].append((a,a+int(row["duration"][0])))
    states=[]
    for row in table(path/"state.xml"):
        a=int(row["start"][0])
        states.append((a,a+int(row["duration"][0]),int(row["state"][0])))
    states.sort()
    require(states and all(x[1]<=y[0] for x,y in zip(states,states[1:])),"state overlap")
    # A 240 ms pause separates requests. Group active intervals per PID,
    # then check each burst against independently recorded client timestamps.
    align=[]
    bursts=[]
    for name,seq in requests.items():
        groups=[]
        for a,b in sorted(active[name]):
            if not groups or a-groups[-1][-1][1]>120_000_000:groups.append([])
            group=groups[-1]
            if group and a<=group[-1][1]:group[-1]=(group[-1][0],max(group[-1][1],b))
            else:group.append((a,b))
        long=[g for g in groups if g[-1][1]-g[0][0]>300_000_000]
        require(len(seq)==4 and len(long)>=len(seq)+1,f"compute bursts {name} {len(long)}")
        for (j,wall,end,decode),group in zip(seq,long[-len(seq):],strict=True):
            span=(group[-1][1]-group[0][0])/1e6
            # Xcode can omit an initial compute interval at wakeup.
            # Use these bursts only as end anchors, never as full GPU totals.
            require(0<span<=wall+2,"compute span")
            align.append(end-group[-1][1])
            bursts.append((j,name,group,wall,end,decode))
    # Independent clocks differ by a fixed epoch and a small response latency.
    spread=(max(align)-min(align))/1e6
    print("end alignment spread ms",round(spread,4))
    require(spread<2,"clock alignment")
    epoch=median(align)
    for j,name,group,wall,end,decode in sorted(bursts):
        # Wall intervals include CPU and queues. Device states are system-wide.
        # Approximate first/feedback split from response time and worker duration.
        right=end-epoch
        left=right-wall*1e6
        split=right-decode*1e6
        require(group[0][0]>=left-2e6 and abs(right-group[-1][1])<=2e6,"request boundary")
        for label,a,b in (("first",left,split),("decode",split,right)):
            frac=defaultdict(float)
            for x,y,s in states:
                if y<=a:continue
                if x>=b:break
                frac[s]+=max(0,min(b,y)-max(a,x))/(b-a)
            print("residency",j,name,label,"unknown",round(100*(1-sum(frac.values())),3),
                  *(f"{k}={100*v:.3f}" for k,v in sorted(frac.items())))
        busy=sum(b-a for a,b in group)
        shares=defaultdict(int)
        for x,y,s in states:
            if y<=group[0][0]:continue
            if x>=group[-1][1]:break
            shares[s]+=sum(max(0,min(b,y)-max(a,x)) for a,b in group)
        coverage=sum(shares.values())/busy
        require(.98<=coverage<=1.000001,"state coverage")
        print("operating",j,name,round(busy/1e6,3),"coverage",round(coverage,5),
              *(f"{k}={100*v/busy:.2f}" for k,v in sorted(shares.items()) if v))
    print("PASS compute intervals aligned to",len(bursts),"requests")


if __name__=="__main__":
    args=[x for x in sys.argv[1:] if x!="--matched"]
    match(Path(args[0]) if args else capture())
