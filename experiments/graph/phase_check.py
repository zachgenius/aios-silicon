"""Require the split and sampled workers to match their own unsplit controls."""
from hashlib import sha256
from pathlib import Path
import json
import math
import os
import struct
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from phase_build import image,check,digest,PATHS,verify_images
from hybrid_replay import packet,run
from hybrid_validate import DISABLED,references
from sequence_paths import short_hits


def logs(lines,key,mode,rows):
    # Each row describes the actual result, including an early stop.
    jobs=len(rows)
    lengths=[n for n,_,_,_ in rows]
    check(f"jobs={jobs} submissions={jobs} waits={jobs}" in lines,"one submission and wait")
    check(f"feedback_steps={sum(k-1 for _,_,k,_ in rows)}" in lines,"feedback count")
    check("feedback_commands=646" in lines,"feedback program")
    hits=(short_hits(lengths) if key in ("narrow","paired") else
          (f"sequence_hits={sum(7<=n<=32 for n in lengths)},{sum(n>32 for n in lengths)}",))
    check(all(hit in lines for hit in hits),"prompt routing")
    measured=[s.split() for s in lines if s.startswith("phase ")]
    stamps=[s for s in lines if s.startswith("ns_per_tick ")]
    if mode!="base":
        check(f"meter {mode} {jobs}" in lines,"mode count")
    if mode not in ("sample","timeline"):
        check(not measured and not stamps,"unexpected meter")
        return []
    check(len(stamps)==1 and math.isfinite(float(stamps[0].split()[1])) and
          float(stamps[0].split()[1])>0,"phase calibration")
    print(key,stamps[0])
    values=[]
    for j,(fields,(n,limit,count,gpu)) in enumerate(zip(measured,rows,strict=True)):
        check(list(map(int,fields[1:6]))==[j,n,limit,count,1+int(limit>1)],"phase header")
        total,prompt,gap,tail,outside=map(float,fields[6:])
        check(total==gpu and prompt>0 and gap>=0 and tail>=0 and
              (count==1 or tail>0) and (limit>1 or gap==tail==0) and
              outside>=-0.002*total-1e-6 and
              abs(total-(prompt+gap+tail+outside))<0.000005,"phase accounting")
        values.append((prompt,gap,tail,outside))
    bounds=[s.split() for s in lines if s.startswith("timeline ")]
    check(len(bounds)==(jobs if mode=="timeline" else 0),"timeline coverage")
    for j,fields in enumerate(bounds):
        t=tuple(map(float,fields[2:]))
        check(int(fields[1])==j and len(t)==8 and min(t)>=-.1 and
              abs(sum(t[2:6])-values[j][3])<.000005,"timeline consistency")
        values[j]+=t
    return values


def audit(key,mode,rows,*,hold=None):
    root=image(key)
    full=mode=="base"
    exe=root/("dump" if full else "phase_audit")
    env=dict(os.environ,AIOS_PHASE=mode)
    if hold is not None:
        check(mode=="timeline","residency audit mode")
        env["AIOS_HOLD"]=hold
        exe=root/"hold_phase_audit"
    data=bytearray()
    for ids,k,eos,_ in rows:
        req=packet(ids,k,64,eos)
        data+=req[:16]+struct.pack("<I",1)+req[16:]
    meta=json.loads((root/"resident.json").read_text())
    size=2*meta["stride"]+next(v["bytes"] for v in meta["outputs"] if not v["state"])
    results=[]
    observed=[]
    with subprocess.Popen([exe],cwd="/",env=env,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE) as p:
        p.stdin.write(data)
        p.stdin.close()
        for ids,k,_,expected in rows:
            raw=p.stdout.read(size) if full else None
            line=p.stdout.readline().split()
            if not line:raise ValueError(p.stderr.read().decode()[-600:])
            h,num,pos,_,gpu,*out=line
            if full:check(len(raw)==size and sha256(raw).hexdigest()==h.decode(),"snapshot frame")
            check(int(num)==1 and int(pos)==len(ids)+len(expected)-1 and
                  list(map(int,out))==expected,"audit trajectory")
            results.append(h)
            observed.append((len(ids),k,len(out),float(gpu)))
        err=p.stderr.read().decode()
        check(p.wait(timeout=60)==0 and not p.stdout.read(1),err[-600:])
    if hold is not None:
        line=next(x for x in err.splitlines() if x.startswith("residency "))
        check(line.split()[1]==hold,"residency setting")
        print(line)
    logs(err.splitlines(),key,mode,observed)
    check(results[0]==results[-1],"request isolation")
    print(key,mode,digest(exe),"jobs",len(rows),"bytes per snapshot",size,"digest",
          sha256(b"".join(results)).hexdigest(),"IDs",sum(v[2] for v in observed))
    return results


def rejects(key):
    exe=image(key)/"phase"
    for data,mode,msg in [(packet([1],2,1),"sample","phase requires"),
                          (packet([1],1),"invalid","phase mode"),
                          (packet([1]*64,2),"sample","request bounds"),
                          (packet([248320],1),"split","token out of range"),
                          (packet([1],1)[:-1],"sample","truncated prompt"),
                          (packet([1],1)*65,"sample","submission limit")]:
        p=subprocess.run([exe],cwd="/",env=dict(os.environ,AIOS_PHASE=mode),input=data,
                         capture_output=True,timeout=90)
        check(p.returncode==1 and msg in p.stderr.decode(),"missing rejection "+msg)
    print(key,"rejected six invalid streams")


def audit_rows():
    a,b=references()
    requests=[(a[:6],59,DISABLED),(b[:32],33,DISABLED)]
    requests+=[((a if n%2 else b)[:n],min(65-n,3),DISABLED)
               for n in (1,2,3,4,5,7,8,9,15,16,17,31,33,63,64)]
    requests+=[(a[:6],1,DISABLED),(a[:6],8,a[6]),(b[:7],8,b[9]),requests[0]]
    gold=run([(ids,k,64,eos) for ids,k,eos in requests])
    rows=[(*row,g[0]) for row,g in zip(requests,gold,strict=True)]
    check([len(row[3]) for row in rows[-4:]]==[1,1,3,59],"EOS coverage")
    return rows


def main():
    verify_images()
    rows=audit_rows()
    for key in PATHS:
        ref=audit(key,"base",rows)
        for mode in ("split","sample","timeline"):
            check(audit(key,mode,rows)==ref,"changed banks or logits")
        rejects(key)
    print("PASS identical banks and scores, greedy IDs, routing, reset, EOS and bounds")


if __name__=="__main__":
    main()
