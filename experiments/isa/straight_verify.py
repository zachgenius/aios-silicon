"""Full-score, cut, tail, feedback, grouping and reuse checks against E185."""
from pathlib import Path
import subprocess
import sys
import numpy as np
from probes import folder,digest,check
from attention_verify import settings,prompt,record,SOURCE,Tokenizer
from causal_groups import submissions
from perf_window import idle_required

def config(group=1):
    return dict(settings(512,group),AIOS_SEGMENT="16")


def run(exe,mode,data,group=1):
    p=subprocess.run([exe,mode],env=config(group),input=data,capture_output=True,timeout=180)
    msg=p.stderr.decode()
    check(p.returncode==0 and "Apple M3 Max" in msg and "policy=native" in msg,msg[-700:])
    return p.stdout


def main(names):
    idle_required()
    ref=folder("scheduled")/"window"
    tok=Tokenizer.from_file(str(SOURCE/"tokenizer.json"))
    fresh=tok.encode("A weather station reports a north wind at twelve knots. The readings are taken at six minute intervals. "
                     "How many complete intervals fit in two hours? Show the calculation.").ids
    check(32<=len(fresh)<256,"fresh")
    rng=np.random.default_rng(186)
    samples=[prompt(4096),fresh,[42],prompt(7),prompt(15),prompt(31),prompt(32),prompt(255),prompt(256),
             prompt(257),prompt(287),prompt(288),prompt(513),rng.integers(3,120000,769).tolist(),fresh]
    print("lengths",list(map(len,samples)))
    expected={}
    for name in ["scheduled",*names]:
        exe=ref if name=="scheduled" else folder(name)/"window"
        print("host",name,digest(exe.read_bytes()))
        for tests,k in (([[42],prompt(64)],1),(samples,4),([samples[0]],64)):
            data=b"".join(record(t,k) for t in tests)
            mode="block" if k==1 else "scores"
            raw=run(exe,mode,data)
            if name=="scheduled":expected[k]=raw
            check(raw==expected[k] and len(raw)>0 and np.isfinite(np.frombuffer(raw,"<f4")).all(),"drift "+name)
            print("exact",name,k,digest(data),digest(raw))
            if k==4:
                y=np.frombuffer(raw,"<f4").reshape(len(tests),k,151936)
                check(y[1].tobytes()==y[-1].tobytes(),"isolation")
                lines=run(exe,"generate",data,16).splitlines()
                for t,row,line in zip(tests,y,lines,strict=True):
                    f=line.split()
                    check(list(map(int,f[:3]))==[len(t),k,submissions(len(t),k,16)] and
                          list(map(int,f[7:]))==row.argmax(1).tolist(),"grouped feedback")
        for bad in (record([],1),record([151936],1),record([1],65),record([1]*32769,1)):
            p=subprocess.run([exe,"generate"],input=bad,env=config(),capture_output=True,timeout=30)
            check(p.returncode==1 and not p.stdout,"rejection")
    idle_required()
    print("PASS 124 full score rows, 65 block positions, grouped feedback and 4 rejections per host")


if __name__=="__main__":
    main(sys.argv[1:])
