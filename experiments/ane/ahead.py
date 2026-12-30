"""E194. Measure real logits and account for every skipped GPU projection."""
import os
from pathlib import Path
import struct
import subprocess
import sys
import numpy as np
from transfer import snapshot,require
sys.path[:0]=["experiments/graph","experiments/isa"]
from test_window import record,prompt
from probes import folder,digest

ROUTES=(0,4,8,15,-15)
ENV=dict(os.environ,AIOS_KV_SLICE="512",AIOS_TILE="square",AIOS_REDUCTION="native",
         AIOS_PREFILL_GROUP="1",AIOS_SEGMENT="16")
GROUPED=os.environ.get("AIOS_FANOUT")=="1"
EXE=folder("fanout" if GROUPED else "ahead")/"window"
PRODUCTS=(EXE.with_name("straight.inc").read_text().count("w.ahead->consume(") if GROUPED else 1)
require(1<=PRODUCTS<=8,"projection count")
BASE=folder("joined")/"window"


def packet(ids,k,route):
    raw=record(ids,k)
    return raw[:8]+struct.pack("<i",route)+raw[8:]


def coverage(msg,requests):
    require("GPU Apple M3 Max " in msg and "policy=native" in msg,"device")
    lines=msg.splitlines()
    times=[r.split()[1:] for r in lines if r.startswith("ahead ")]
    schedules=[list(map(int,r.split()[1:])) for r in lines if r.startswith("schedule ")]
    results=[]
    for (n,route),row,sched in zip(requests,times,schedules,strict=True):
        full=n//256
        count=0 if route==0 else full//4 if abs(route)==4 else full//2 if abs(route)==8 else max(0,full-1)
        require(list(map(int,row[:2]))==[count,count],"coverage")
        if n==4096:require(sched==[1299,1777-count*PRODUCTS,0],"GPU dispatch count")
        host,evaluate,intersection=map(float,row[2:])
        require(np.isfinite([host,evaluate,intersection]).all() and 0<=intersection<=evaluate<=host,"intervals")
        require((evaluate>0)==(count>0) and (route>0 or intersection==0),"serial overlap")
        results.append((count,host,evaluate,intersection))
    return results


def run(path,data):
    r=subprocess.run([path,"scores"],input=data,capture_output=True,env=ENV,timeout=150)
    require(r.returncode==0,r.stderr.decode()[-1000:])
    y=np.frombuffer(r.stdout,"<f4").reshape(-1,151936)
    require(np.isfinite(y).all(),"nonfinite score")
    return y,r.stderr.decode()


def verify():
    require(ENV.get("WITH_ANE")=="1","opt in")
    snapshot()
    print("images",digest(BASE.read_bytes()),digest(EXE.read_bytes()))
    a=prompt(4096)
    b=np.random.default_rng(197 if GROUPED else 194).integers(2,120000,1077).tolist()
    samples=[(a,64),(b,4),(prompt(255),2),(a,4)]
    raw=b"".join(record(ids,k) for ids,k in samples)
    print("requests",[(len(ids),k) for ids,k in samples],digest(raw))
    ref,_=run(BASE,raw)
    require(len(ref)==74 and ref[:4].tobytes()==ref[-4:].tobytes(),"reference")
    print("reference scores",digest(ref.tobytes()),"ids",ref[:64].argmax(1).tolist())
    requests=[(len(ids),r) for r in ROUTES for ids,k in samples]
    data=b"".join(packet(ids,k,r) for r in ROUTES for ids,k in samples)
    rows,msg=run(EXE,data)
    times=coverage(msg,requests)
    rows=rows.reshape(len(ROUTES),*ref.shape)
    require(rows[0].tobytes()==ref.tobytes(),"GPU path changed")
    require(rows[-1].tobytes()==rows[-2].tobytes(),"serial mismatch")
    for i,(route,y) in enumerate(zip(ROUTES,rows,strict=True)):
        require(y[:4].tobytes()==y[-4:].tobytes() and y[68:70].tobytes()==ref[68:70].tobytes(),"isolation")
        delta=y.astype("f8")-ref
        rel=np.linalg.norm(delta,axis=1)/np.linalg.norm(ref.astype("f8"),axis=1)
        matched=(y.argmax(1)==ref.argmax(1))
        passed=bool(rel.max()<1e-4 and matched.all())
        print("route",route,"score_hash",digest(y.tobytes()),"4k_count_host_eval_overlap_ms",*times[4*i])
        print("accuracy",route,"4k_max_rel",rel[:64].max(),"other_max_rel",rel[64:70].max(),
              "peak_abs",abs(delta).max(),"ids",matched[:64].sum(),matched.sum(),"eligible",int(passed))
        require((rel.max()>0)==(route!=0),"inactive split")
    bad=packet([1],1,1)
    for data,env in [(bad,ENV),(packet([1],1,0),dict(ENV,WITH_ANE="0")),(packet([],1,0),ENV),
                     (packet([151936],1,0),ENV),(packet([1],65,0),ENV)]:
        p=subprocess.run([EXE,"generate"],input=data,capture_output=True,env=env,timeout=10)
        require(p.returncode==1 and not p.stdout,"rejection")
    snapshot()
    print("PASS routing, GPU identity, serial identity, isolation and five rejections. Eligibility above.")


if __name__=="__main__":
    verify()
