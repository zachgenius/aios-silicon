"""Full score gate for online attention, including grouped prefill and hostile reuse order."""
import re
import subprocess
from pathlib import Path
import tempfile
import numpy as np
from causal_block import ROOT,env,record,prompt,source,close,Tokenizer,SOURCE
from causal_groups import reject,submissions
from probes import check,digest,folder

IMAGE=folder("attention")
SLICES=(256,512,1024)


def settings(size,interval=1):
    return dict(env("native"),AIOS_KV_SLICE=str(size),AIOS_PREFILL_GROUP=str(interval))


def calls(n):
    tiles,tail=divmod(n,256)
    return 27*(tiles+int(tail>=32))+int(tail==0 or tail>=32)


def invoke(size,interval,mode,data,lengths):
    root=IMAGE if size else ROOT
    p=subprocess.run([root/"window",mode],input=data,capture_output=True,timeout=180,
                     env=settings(size,interval))
    msg=p.stderr.decode()
    check(p.returncode==0 and "Apple M3 Max" in msg and "policy=native" in msg,msg[-500:])
    if size:
        check(f"online slice={size} " in msg,"slice")
        check(list(map(int,re.findall(r"online calls=(\d+)",msg)))==list(map(calls,lengths)),"coverage")
    print(size,interval,mode,*[s for s in msg.splitlines() if s.startswith(("GPU ","online slice="))][:2])
    return p.stdout


def main():
    for name in ("window","directSplit8x16.archive","onlineMerge.archive"):
        print(name,digest((IMAGE/name).read_bytes()))
    t=Tokenizer.from_file(str(SOURCE/"tokenizer.json"))
    fresh=t.encode("A small factory runs its production line during the morning shift. Six machines each make five screws every hour. After two hours, a technician "
                   "removes eight defective screws. How many good screws remain in the bin?").ids
    check(32<=len(fresh)<256,"fresh prompt")
    rng=np.random.default_rng(1627)
    random=rng.integers(2,120000,769).tolist()
    tests=[prompt(4096),fresh,prompt(5),prompt(31),prompt(32),prompt(255),prompt(256),
           prompt(257),prompt(288),prompt(513),random,prompt(1024),fresh]
    lengths=list(map(len,tests))
    k=4
    data=b"".join(record(x,k) for x in tests)
    print("requests",lengths,"calls",list(map(calls,lengths)),"workload",digest(data))
    def scores(size,interval):
        raw=invoke(size,interval,"scores",data,lengths)
        y=np.frombuffer(raw,"<f4").reshape(len(tests),k,151936)
        check(np.isfinite(y).all() and y[1].tobytes()==y[-1].tobytes(),"finite and isolation")
        print("score hash",digest(raw))
        return y
    ref=scores(0,1)
    models={}
    for size,interval in [(s,1) for s in SLICES]+[(512,16)]:
        y=scores(size,interval)
        close(y,ref)
        check(np.array_equal(y.argmax(2),ref.argmax(2)),"greedy drift")
        check(y[2:4].tobytes()==ref[2:4].tobytes(),"single-row fallback")
        if interval!=1:check(y.tobytes()==models[size].tobytes(),"submission drift")
        models[size]=y
        lines=invoke(size,interval,"generate",data,lengths).splitlines()
        for n,row,line in zip(lengths,y,lines,strict=True):
            f=line.split()
            check(list(map(int,f[:3]))==[n,k,submissions(n,k,interval)] and
                  list(map(int,f[7:]))==row.argmax(1).tolist(),"feedback")
    for bad in (record([1],65),record([],1),record([151936],1),record([1]*32769,1)):
        reject(IMAGE/"window","generate",bad,b"")
    p=subprocess.run([IMAGE/"window","generate"],env=settings(255),input=record(fresh,1),
                     capture_output=True,timeout=30)
    check(p.returncode==1 and not p.stdout and b"KV slice" in p.stderr,"invalid slice")
    with tempfile.TemporaryDirectory(dir=IMAGE) as tmp:
        d=Path(tmp)
        for p in IMAGE.iterdir():
            if p.name in ("data.bin","window") or (p.suffix in (".metallib",".archive") and
                                                     p.name!="onlineMerge.archive"):
                (d/p.name).hardlink_to(p)
        reject(d/"window","generate",record(fresh,1),b"missing archive")
    import torch
    model=source()
    with torch.no_grad():
        for i in (1,4,6,7,9,10):
            ids=ref[i].argmax(1).tolist()
            want=model(input_ids=torch.tensor([tests[i]+ids[:-1]]),use_cache=False,
                       logits_to_keep=k).logits[0].numpy()
            print("source",lengths[i],ids)
            check(ids==want.argmax(1).tolist(),"source drift")
            close(np.stack([models[s][i] for s in SLICES]),want)
    print("PASS 52 rows per path, all IDs, 24 uncached source rows per slice, 6 rejections")


if __name__=="__main__":
    main()
