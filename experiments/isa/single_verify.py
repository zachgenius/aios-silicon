"""E182. Fixed accuracy gate on common histories including fresh uncached source checks."""
import re
import subprocess
import numpy as np
from attention_verify import IMAGE,settings,record,prompt,source,Tokenizer,SOURCE,check,digest,calls
from probes import folder
from causal_groups import reject
from perf_window import idle_required


def invoke(path,width,bits,tests,k):
    data=b"".join(record(x,k) for x in tests)
    env=dict(settings(512),AIOS_SEGMENT=str(width))
    p=subprocess.run([path/"window","scores"],env=env,input=data,capture_output=True,timeout=180)
    msg=p.stderr.decode()
    check(p.returncode==0 and "Apple M3 Max" in msg and "policy=native" in msg,msg[-600:])
    lengths=list(map(len,tests))
    check(list(map(int,re.findall(r"online calls=(\d+)",msg)))==list(map(calls,lengths)),"tiles")
    if width:
        # Intermediate prompt rows stop at the last cache append.
        expected=[28*(k-1)+(27*(n%256)+1 if 0<n%256<32 else 0) for n in lengths]
        got=re.findall(rf"single width={width} bytes={bits//8} calls=(\d+)",msg)
        check(list(map(int,got))==expected and "scores=0 " in msg,f"single coverage {got} {expected} {msg[-320:]}")
        check(f"cache={56*8*128*(4096+k-1)*(bits//8)}\n" in msg,"storage")
    y=np.frombuffer(p.stdout,"<f4").reshape(len(tests),k,151936)
    check(np.isfinite(y).all(),"finite")
    if len(tests)>1:check(y[1].tobytes()==y[-1].tobytes(),"isolation")
    print("rows",bits,width,len(tests)*k,digest(data),digest(p.stdout))
    return y


def assess(label,y,ref):
    errors=[]
    mismatches=[]
    for i,(got,want) in enumerate(zip(y,ref,strict=True)):
        for j,(a,b) in enumerate(zip(got,want,strict=True)):
            target=b.astype("f8")
            errors.append(float(np.linalg.norm(a-target)/max(1e-10,np.linalg.norm(target))))
            if a.argmax()!=b.argmax():
                mismatches.append((i,j))
                break
    print(label,"aligned",len(errors),"worst",max(errors),"over",sum(x>=1e-4 for x in errors),
          "first differences",mismatches)
    return not mismatches and max(errors)<1e-4


def main():
    idle_required()
    t=Tokenizer.from_file(str(SOURCE/"tokenizer.json"))
    fresh=t.encode("At dawn the ferry carries twelve passengers. At the first island five leave and nine board. "
                   "The captain stays aboard. How many passengers are on the ferry now?").ids
    check(32<=len(fresh)<256,"text")
    noise=np.random.default_rng(182).integers(5,110000,289).tolist()
    tests=[prompt(4096),fresh,[42],prompt(15),prompt(31),prompt(32),prompt(255),prompt(256),
           prompt(257),prompt(287),noise,prompt(512),prompt(513),fresh]
    print("lengths",list(map(len,tests)))
    ref=invoke(IMAGE,0,32,tests,4)
    long=invoke(IMAGE,0,32,tests[:1],64)
    check(ref[0].tobytes()==long[0,:4].tobytes(),"capacity")
    results={}
    for bits in (32,16):
        path=folder("single"+str(bits))
        print("host",bits,digest((path/"window").read_bytes()))
        for width in (8,16,32) if bits==32 else (16,):
            small=invoke(path,width,bits,tests,4)
            big=invoke(path,width,bits,tests[:1],64)
            check(small[0].tobytes()==big[0,:4].tobytes(),"span")
            ok=assess("boundary",small,ref)
            ok=assess("long",big,long) and ok
            results[bits,width]=(small,ok)
        for bad in (record([1],65),record([],1),record([151936],1),record([1]*32769,1)):
            reject(path/"window","generate",bad,b"")
        p=subprocess.run([path/"window","generate"],input=record([1],1),capture_output=True,
                         env=dict(settings(512),AIOS_SEGMENT="9"),timeout=30)
        check(p.returncode==1 and b"segment" in p.stderr and not p.stdout,"invalid width")
    import torch
    model=source()
    indices=[1,2,4,5,7,8,10,12]
    with torch.no_grad():
        targets=np.stack([model(input_ids=torch.tensor([tests[i]+ref[i,:-1].argmax(1).tolist()]),
                      use_cache=False,logits_to_keep=4).logits[0].numpy() for i in indices])
    check(assess("control vs checkpoint",ref[indices],targets),"reference")
    for (bits,width),(y,ok) in results.items():
        ok=assess("checkpoint",y[indices],targets) and ok
        print("decision",bits,width,"accept" if ok else "reject")
        if bits==32:check(ok,"FP32 drift")
    print("PASS 120 rows per candidate, 32 source checks per path, 10 rejections")


if __name__=="__main__":
    main()
