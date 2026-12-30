"""E160. Check the compiled reuse plan on mixed requests, including tails."""
import re
import subprocess
import numpy as np
from probes import folder,digest,check
from causal_block import ROOT,env,record,source,close,prompt,SOURCE,Tokenizer
from causal_groups import submissions,reject


def counts(n):
    # On this captured graph a final tile needs 196 projections, an
    # intermediate tile stops after 192. One-row calls do not use scratch.
    full,tail=divmod(n,256)
    tiles=full+int(tail>=32)
    final=int(tiles>0 and (tail==0 or tail>=32))
    return (tiles*109+final*3,tiles*83+final)


def main():
    shared=folder("shared")
    print("image",digest((shared/"window").read_bytes()),"plan",digest((shared/"packing.inc").read_bytes()))
    t=Tokenizer.from_file(str(SOURCE/"tokenizer.json"))
    fresh=t.encode("On a shelf there are 7 blue books and 9 green books. "
                   "I take two blue books off the shelf and return one green book. "
                   "How many books are on the shelf now?").ids
    check(32<=len(fresh)<256,"fixture")
    samples=[prompt(4096),fresh,prompt(5),prompt(31),prompt(32),prompt(255),
             prompt(256),prompt(257),prompt(288),prompt(513),fresh]
    k=4
    data=b"".join(record(x,k) for x in samples)
    lengths=list(map(len,samples))
    expect=list(map(counts,lengths))
    print("requests",lengths,"payload",digest(data),"issued and skipped",expect)
    baseline=subprocess.check_output([ROOT/"window","scores"],input=data,env=env("native"),timeout=180)
    y=np.frombuffer(baseline,"<f4").reshape(len(samples),k,151936)
    check(np.isfinite(y).all() and y[1].tobytes()==y[-1].tobytes(),"reference")
    for interval in (1,16):
        for mode in ("scores","generate"):
            p=subprocess.run([shared/"window",mode],input=data,capture_output=True,timeout=180,
                             env=dict(env("native"),AIOS_PREFILL_GROUP=str(interval)))
            msg=p.stderr.decode()
            check(p.returncode==0 and "Apple M3 Max" in msg and "policy=native" in msg,msg[-500:])
            actual=[(int(a),int(b)) for a,b in re.findall(r"packing issued=(\d+) reused=(\d+)",msg)]
            check(actual==expect,"pack coverage "+str(actual))
            if mode=="scores":
                check(p.stdout==baseline,"score drift")
                print(interval,"full score bytes",len(baseline),digest(baseline))
            else:
                for n,r,line in zip(lengths,y,p.stdout.splitlines(),strict=True):
                    f=line.split()
                    check(list(map(int,f[:3]))==[n,k,submissions(n,k,interval)]
                          and list(map(int,f[7:]))==r.argmax(1).tolist(),"generation")
                print(interval,"PASS greedy IDs, submissions and exact dispatch counts")
    for raw in (record([0],65),record([0]*32769,1),record([151936],1),record([],1)):
        reject(shared/"window","generate",raw,b"")
    import torch
    model=source()
    with torch.no_grad():
        for i in (1,4,6,7,8):
            ids=y[i].argmax(1).tolist()
            x=torch.tensor([samples[i]+ids[:-1]])
            want=model(input_ids=x,use_cache=False,logits_to_keep=k).logits[0].numpy()
            print("uncached source",lengths[i],ids)
            close(y[i],want)
            check(ids==want.argmax(1).tolist(),"source greedy drift")
    print("PASS 44 exact score rows per interval, 20 source rows, isolation and four rejections")


if __name__=="__main__":
    main()
