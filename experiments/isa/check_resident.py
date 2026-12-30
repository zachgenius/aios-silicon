"""Compare the G15S schedules on exactly the same graph and inputs."""
from statistics import median
import subprocess
import sys
import numpy as np
from paired import case,pack,check
from resident import compile_resident


def run(exe,x,mode):
    p=subprocess.run([exe,mode],input=x,capture_output=True,cwd="/",timeout=120)
    msg=p.stderr.decode()
    check(not p.returncode,msg[:1000])
    return p.stdout,[line.split()[1:] for line in msg.splitlines() if line.startswith("job ")]


def verify(name,keys):
    g,samples,target=case(name)
    exe,control,waits=compile_resident(g)
    a,b=[pack(g,s) for s in samples]
    payload=a+b+a
    old,_=run(control,payload,"--reuse")
    size=target[0].nbytes
    check(waits["R"]=={"projection":1,"encoder":41}[name] and waits["F"]==1,"coverage")
    check(len(old)==3*size and old[:size]==old[-size:] and old[:size]!=old[size:2*size],"control")
    results={}
    for key in keys:
        raw,rows=run(exe,payload,key)
        check(len(rows)==3 and all(r[0]==key and int(r[-1])==waits[key] and
              int(r[-3])==waits["R"] for r in rows),"coverage")
        check(len(raw)==3*size and raw[:size]==raw[-size:] and raw[:size]!=raw[size:2*size],"isolation")
        y=np.frombuffer(raw[:2*size],dtype="f4").reshape(target.shape)
        delta=y.astype("f8")-target
        err=float(np.abs(delta).max())
        rel=float(max(np.linalg.norm(d)/np.linalg.norm(t) for d,t in zip(delta,target)))
        diffs=int(np.count_nonzero(np.frombuffer(raw[:2*size],"u4")!=np.frombuffer(old[:2*size],"u4")))
        print(name,key,"dispatches",rows[0][-2],"waits",waits[key],"changed FP32 values",diffs,
              "source max_abs",err,"max relative L2",rel,"screen ms",median(float(r[1]) for r in rows))
        check(raw==old or (key=="F" and name=="encoder"),"strict drift")
        check(err<1e-4 and rel<1e-4,"source drift")
        if name=="projection":
            check(target.tobytes()==raw[:2*size],"projection bits")
        results[key]=raw
    print("PASS",name,keys,"matrix coverage, waits, reference and A/B/A")
    return exe,waits,(a,b),results


if __name__=="__main__":
    verify("encoder",sys.argv[1])
