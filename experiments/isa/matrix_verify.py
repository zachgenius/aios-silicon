"""E156. Gate the alternate projection on complete cached generation."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import numpy as np
from causal_block import ROOT,env,record,prompt,source,close
from causal_groups import reject,submissions
from matrix_emit import KEY,emit,folder,digest,check


def install(dest,variant):
    for p in ROOT.iterdir():
        if p.name=="data.bin":
            (dest/p.name).hardlink_to(p)
        elif p.name in ("window","manifest.json") or p.suffix in (".archive",".metallib"):
            src=variant/p.name if p.stem==KEY else p
            shutil.copy2(src,dest/p.name)


def run(root,mode,data):
    p=subprocess.run([root/"window",mode],input=data,capture_output=True,timeout=240,env=env("native"))
    check(p.returncode==0 and b"policy=native" in p.stderr and b"Apple M3 Max" in p.stderr,
          p.stderr.decode()[-500:])
    return p.stdout


def verify():
    tiles=folder("tiles")
    name=KEY+".archive"
    air=KEY+".metallib"
    diagnostic=tiles/"diagnostic"
    alt=tiles/"alternate"
    check((alt/name).read_bytes()==emit((diagnostic/name).read_bytes(),True)
          and (alt/air).read_bytes()==(diagnostic/air).read_bytes(),"stale tile")
    candidate=Path(tempfile.mkdtemp(dir="build/isa",prefix="matrix-")).resolve()
    install(candidate,alt)
    print("window",digest((candidate/"window").read_bytes()),"tile",digest((candidate/name).read_bytes()))
    sizes=[4096,5,31,32,33,255,256,257,513,32]
    tests=list(map(prompt,sizes))
    count=4
    data=b"".join(record(x,count) for x in tests)
    print("inputs",sizes,digest(data))
    baseline=run(ROOT,"scores",data)
    raw=run(candidate,"scores",data)
    y=np.frombuffer(raw,"<f4").reshape(len(tests),count,151936)
    check(raw==baseline and np.isfinite(y).all() and y[3].tobytes()==y[-1].tobytes(),"score drift")
    print("exact score bytes",len(raw),digest(raw))
    lines=run(candidate,"generate",data).splitlines()
    for n,r,line in zip(sizes,y,lines,strict=True):
        f=line.split()
        check(list(map(int,f[:3]))==[n,count,submissions(n,count,1)] and
              list(map(int,f[7:]))==r.argmax(1).tolist(),"generation")
    sample=record(tests[6],count)
    with tempfile.TemporaryDirectory(dir="build/isa") as tmp:
        d=Path(tmp)
        install(d,diagnostic)
        other=run(d,"scores",sample)
        check(len(other)==y[6].nbytes and other!=y[6].tobytes(),"inactive square tile")
        (d/name).unlink()
        reject(d/"window","generate",sample,b"missing archive")
        print("diagnostic changes logits",digest(other),"missing archive rejected")
    reject(candidate/"window","generate",record([0],65),b"request bounds")
    reject(candidate/"window","generate",record([0]*32769,1),b"request bounds")
    reject(candidate/"window","generate",record([151936],1),b"token range")
    import torch
    model=source()
    with torch.no_grad():
        for i in (3,5,6,7,8):
            ids=y[i].argmax(1).tolist()
            x=torch.tensor([tests[i]+ids[:-1]])
            want=model(input_ids=x,use_cache=False,logits_to_keep=count).logits[0].numpy()
            print("uncached source",sizes[i],ids)
            close(y[i],want)
            check(ids==want.argmax(1).tolist(),"source greedy drift")
    Path("build/isa/matrix").write_text(str(candidate)+"\n")
    print("PASS 40 score rows and greedy IDs, 20 source rows, isolation, diagnostic, four rejections")


if __name__=="__main__":
    verify()
