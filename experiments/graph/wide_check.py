"""Gate 512-row prefill on the same active state, vocabulary and bounds as E299."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import numpy as np
from test_window import prompt,record
from ir import check

def image(key):
    path=Path(Path("build/isa",key).read_text().strip())
    plan=json.loads((path/"manifest.json").read_text())
    b=plan["binding"]
    check(hashlib.sha256((path/"window").read_bytes()).hexdigest()==b["worker"],"worker drift")
    check(b["paired"] and b["launch"]==dict(product=128,query=256),"launch")
    check((b["tile"],b["short"]["width"])==((256,64) if key=="mixed" else (512,256)),"tile")
    archives=b["archives"].copy()
    for prefix,part in (("op",plan),("prefill",plan["prefill"]),("short",b["short"])):
        archives.update({prefix+str(i):sha for i,sha in enumerate(part["archives"])})
    check({x.stem:hashlib.sha256(x.read_bytes()).hexdigest() for x in path.glob("*.archive")}==archives,"archives")
    print("image",key,b["worker"],plan["weights_sha256"],"archives",len(archives))
    return path,plan


def invoke(path,mode,wire):
    p=subprocess.run([path/"window",mode],input=wire,capture_output=True,timeout=240,
                     env=dict(os.environ,AIOS_REPORT_TILES="1"))
    log=p.stderr.decode()
    check(p.returncode==0 and "GPU Apple M3 Max" in log,log[-500:])
    return p.stdout,log


def cache(path,wire,size,env=None):
    with tempfile.TemporaryFile(dir="build/isa") as f:
        p=subprocess.run([path/"window","state"],input=wire,env=env,stdout=f,stderr=subprocess.PIPE,
                         timeout=240,check=True)
        check(f.tell()==size,"active state extent")
        print(p.stderr.decode().splitlines()[0])
        f.seek(0)
        return hashlib.file_digest(f,"sha256").hexdigest()


def main():
    base,a=image("mixed")
    path,b=image("wide-candidate")
    check(a["weights_sha256"]==b["weights_sha256"] and
          all(a["binding"][k]==b["binding"][k] for k in ("capacity","links","heads","kv","states","dim")),
          "weight or state mismatch")
    check(len(b["prefill"]["dense"])==196 and all(p["rows"]==512 for p in b["prefill"]["dense"]),"dense width")
    for lengths,k in (([1025,1,31,32,64,255,256,257,287,288,511,512,513,543,544,767,768,769,799,800,1024,1025],4),
                      ([4096],32)):
        wire=b"".join(record(prompt(n) if n>=5 else [1],k) for n in lengths)
        scores,_=invoke(path,"scores",wire)
        ref,_=invoke(base,"scores",wire)
        check(len(scores)==len(lengths)*k*151936*4 and scores==ref,"score drift")
        rows=np.frombuffer(scores,"<f4").reshape(len(lengths),k,151936)
        check(np.isfinite(rows).all(),"nonfinite logits")
        out,log=invoke(path,"generate",wire)
        paths=re.findall(r"tiles (\d+) (\d+) (\d+) (\d+)",log)
        for n,line,counts,ids in zip(lengths,out.splitlines(),paths,rows.argmax(2).tolist(),strict=True):
            tail=n%256 if n%256<32 else 0
            blocks=(n-tail+255)//256
            check(tuple(map(int,counts))==(n,blocks//2,blocks%2,tail),"tile schedule")
            check(int(line.split()[2])==(blocks+1)//2+tail+1 and list(map(int,line.split()[7:]))==ids,"feedback")
        size=sum(n+k-1 for n in lengths)*56*8*128*4
        state=cache(path,wire,size)
        check(state==cache(base,wire,size),"cache drift")
        print("exact",lengths,k,"fixture",hashlib.sha256(wire).hexdigest(),
              "scores",hashlib.sha256(scores).hexdigest(),"KV",size,state)
    for n,k in ((0,1),(1,65),(32769,1)):
        p=subprocess.run([path/"window","generate"],input=record([1]*n,k),capture_output=True,timeout=10)
        check(p.returncode==1 and not p.stdout and b"request bounds" in p.stderr,"limits")
    for n in (512,768):
        wire=record(prompt(n),4)
        line,_=invoke(path,"generate",wire)
        first=int(line.split()[7])
        eos,_=invoke(path,"eos",wire[:8]+first.to_bytes(4,"little")+wire[8:])
        check(int(eos.split()[1])==1 and int(eos.split()[7])==first,"immediate stop")
    Path("build/isa/wide").write_text(str(path)+"\n")
    print("PASS complete rows, active KV, schedules, request boundaries and EOS")


if __name__=="__main__":main()
