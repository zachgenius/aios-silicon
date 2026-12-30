"""E150. Verify grouped prompt writes, 4K logits, alternating lengths and hard limits."""
import struct
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from causal_block import env,ROOT,BASE,record,prompt,check,digest


def submissions(n,limit,group):
    chunks=n//256+(1 if n%256>=32 else n%256)
    return (chunks+group-1)//group+int(limit>1)


def invoke(engine,group,mode,data):
    exe=(BASE if engine=="e125" else ROOT)/"window"
    p=subprocess.run([exe,mode],input=data,capture_output=True,timeout=300,
                     env=dict(env(engine),AIOS_PREFILL_GROUP=str(group)))
    check(p.returncode==0,p.stderr.decode()[-800:])
    return p.stdout


def reject(exe,mode,data,message,group="1"):
    p=subprocess.run([exe,mode],input=data,env=dict(env("native"),AIOS_PREFILL_GROUP=group),
                     capture_output=True,timeout=30)
    check(p.returncode==1 and not p.stdout and message in p.stderr,"missing rejection "+repr(message))


def verify():
    tests=[(4096,12),(5,12),(31,1),(32,3),(257,4),(288,4),(513,4),(5,12)]
    payload=b"".join(record(prompt(n),k) for n,k in tests)
    print("binary",digest((ROOT/"window").read_bytes()),"requests",tests,digest(payload))
    truth=None
    for key,group in [("e125",1),("native",1),("native",4),("native",16)]:
        raw=invoke(key,group,"scores",payload)
        y=np.frombuffer(raw,"<f4").reshape(-1,151936)
        check(y.shape[0]==sum(k for _,k in tests) and np.isfinite(y).all(),"score rows")
        check(truth is None or truth==raw,"logit bits")
        truth=raw
        check(y[12:24].tobytes()==y[-12:].tobytes(),"stale request")
        print(key,group,"rows",len(y),"sha",digest(raw))
        lines=invoke(key,group,"generate",payload).splitlines()
        pos=0
        for (n,k),line in zip(tests,lines,strict=True):
            fields=line.split()
            check(list(map(int,fields[:3]))==[n,k,submissions(n,k,group)],"submissions")
            check(y[pos:pos+k].argmax(1).tolist()==list(map(int,fields[7:])),"generation")
            pos+=k
    exe=ROOT/"window"
    for data in [b"x",struct.pack("<II",32769,1),record([],1),record([0],65),
                 record([0],0),record([1],2)[:-1],record([151936],1)]:
        reject(exe,"generate",data,b"")
    reject(exe,"block",record([1]*65,1),b"block input")
    reject(exe,"generate",record([2],1),b"prefill interval","17")
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
        d=Path(tmp)
        for p in ROOT.iterdir():
            if p.name in ("data.bin","window") or (p.suffix in (".metallib",".archive") and
                                                     p.name!="nativestep8.archive"):
                (d/p.name).hardlink_to(p)
        reject(d/"window","generate",record([42],1),b"missing archive")
    print("PASS grouped prefill, full scores, generated IDs, reuse and ten rejections")


if __name__=="__main__":
    verify()
