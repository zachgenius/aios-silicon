"""Live sequence correctness gate. Dump mode is never used for timings."""
from pathlib import Path
from hashlib import sha256
import json
import struct
import subprocess
import numpy as np
import torch
from tokenizers import Tokenizer

from hybrid_replay import check,link,packet,run
from hybrid_validate import DISABLED,references
from hybrid_original import original,SOURCE
from tile_validate import check_counts
from sequence_paths import image,KEYS,LIVE,STEPS,SHORT,short_hits


def snapshots(path,rows,mode):
    spec=json.loads((path/"resident.json").read_text())
    stride=spec["stride"]
    scores, *rest=[v for v in spec["outputs"] if not v["state"]]
    length=2*stride+scores["bytes"]
    wire=bytearray()
    for row in rows:
        raw=packet(*row)
        wire+=raw[:16]+struct.pack("<I",mode)+raw[16:]
    p=subprocess.Popen([path/"dump"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE,cwd="/")
    try:
        p.stdin.write(wire)
        p.stdin.close()
        data=[]
        for row in rows:
            raw=p.stdout.read(length)
            if len(raw)!=length:
                print(p.stderr.read().decode()[-1400:])
                raise ValueError("incomplete audit")
            digest,num,seen,_,_,*ids=p.stdout.readline().split()
            check(sha256(raw).hexdigest()==digest.decode() and int(seen)==len(row[0])+len(ids)-1,
                  "audit frame")
            data.append((raw,list(map(int,ids))))
        check(p.wait(timeout=60)==0 and not p.stdout.read(1),"snapshot worker")
        log=p.stderr.read().decode()
        print(log.strip())
        hits=[sum(int(mode==1 and len(row[0])==n and row[2]>=n and
              (n==32 or path.name.endswith("-scan"))) for row in rows) for n in (32,64)]
        if path.name in LIVE+STEPS:
            active=[len(x) for x,_,interval,_ in rows if mode==1 and 7<=len(x)<=interval]
            hits=[sum(n<=32 for n in active),sum(n>32 for n in active)]
        if path.name in STEPS:
            count=sum(len(ids)-1 for _,ids in data) if mode==1 else 0
            check(f"feedback_steps={count}\n" in log,"feedback count")
        if path.name in SHORT:
            lengths=[len(x) for x,_,interval,_ in rows if mode==1 and len(x)<=interval]
            check(all(hit in log.splitlines() for hit in short_hits(lengths)),"wrong short path")
        else:
            check(f"sequence_hits={hits[0]},{hits[1]}\n" in log,"wrong dispatch path")
        return data
    finally:
        if p.poll() is None:
            p.kill()
            p.wait()


def errors(path,raw,ref):
    spec=json.loads((path/"resident.json").read_text())
    stride=spec["stride"]
    states=[v for v in spec["outputs"] if v["state"]]
    scores=next(v for v in spec["outputs"] if not v["state"])
    peak=0.
    def compare(start,v):
        end=start+v["bytes"]
        if v["dtype"]=="int64":
            check(raw[start:end]==ref[start:end],"counter mismatch")
            return 0.
        check(v["dtype"]=="float32","unsupported field")
        a,b=(np.frombuffer(x,dtype="<f4",count=v["bytes"]//4,offset=start).astype(float)
             for x in (raw,ref))
        err=float(np.sqrt(np.square(a-b).sum()/max(1.e-24,np.square(b).sum())))
        check(np.isfinite(err),"nonfinite error")
        return err
    for bank in (0,1):
        start=bank*stride
        for v in states:
            peak=max(peak,compare(start,v))
            start+=(v["bytes"]+255)//256*256
        check(start==(bank+1)*stride,"state coverage")
    return peak,compare(2*stride,scores)


@torch.no_grad()
def fresh(keys=("panel-scan","matrix-scan"),shapes=((32,8),(64,1))):
    model=original()
    tokenizer=Tokenizer.from_file(str(SOURCE/"tokenizer.json"))
    prompts=[
        "A courier takes three trains to get home. The first departs at nine and the second leaves an hour later. Explain the timetable in a few sentences. ",
        "def count_pairs(values, target):\n    # Return the number of pairs whose sum equals target. Ignore duplicate indices. Use a dictionary.\n    ",
        "雨停之后，小船沿着河岸向东漂去。岸边的树下有两位旅人正在翻看一张旧地图，他们决定在日落之前找到一座古老的石桥。"]
    rows=[]
    for text in prompts:
        ids=tokenizer.encode(text*5,add_special_tokens=False).ids
        check(len(ids)>=64,"fresh prompt length")
        rows.extend((ids[:n],limit,64,DISABLED) for n,limit in shapes)
    for key in keys:
        results=run(rows,image(key)/"generate")
        for row,(out,_,_) in zip(rows,results,strict=True):
            ids=row[0]
            logits=model(input_ids=torch.tensor([ids+out[:-1]]),use_cache=False).logits
            gold=logits.argmax(-1)[0,len(ids)-1:].tolist()
            print("cold",key,len(ids),len(out),out,"disagreements",sum(a!=b for a,b in zip(out,gold)))
            check(out==gold and torch.isfinite(logits).all(),"fresh reference")


def main():
    torch.set_num_threads(4)
    seqs=references()
    rows=[(s[:n],k,64,DISABLED) for s in seqs for n,k in ((32,1),(64,1),(32,33))]
    rows+=[rows[0],(seqs[1][:32],8,64,seqs[1][32])]
    # Compare the independent scalar schedule and snapshot both bank parities.
    ref=None
    for key in KEYS:
        path=image(key)
        print("validate",key,path)
        link(path,scheduled=True,tile=True,sequence=True,audit=True,dump=True)
        link(path,scheduled=True,tile=True,sequence=True)
        if ref is None:
            ref=snapshots(path,rows,0)
        results=snapshots(path,rows,1)
        for (raw,ids),(gold,tokens),row in zip(results,ref,rows,strict=True):
            a,b=errors(path,raw,gold)
            print("check",key,len(row[0]),len(ids),"bytes equal",raw==gold,
                  "greedy equal",ids==tokens,"state max relative L2",a,"scores",b)
            check(ids==tokens and max(a,b)<1e-4,"state, logits or tokens")
            if key.startswith("panel"):
                check(raw==gold,"exact accumulation drift")
        check(results[0]==results[-2] and len(results[-1][1])==1,"reset or stop")
        del results
        extra=[(seqs[0][:n],65-n,64,DISABLED) for n in (6,31,33,61,63)]
        extra+=[(seqs[0][:32],1,16,DISABLED),(seqs[0][:32],8,32,DISABLED)]
        for row,(ids,_,_) in zip(rows+extra,run(rows+extra,path/"generate"),strict=True):
            tokens,limit,_,eos=row
            seq=next(s for s in seqs if s[:len(tokens)]==tokens)
            expected=seq[len(tokens):len(tokens)+limit]
            check(ids==(expected[:expected.index(eos)+1] if eos in expected else expected),"production")
        if key.endswith("-scan"):
            check_counts(path,4)
    fresh()
    print("PASS live state and score checks, production feedback, reset, EOS and uncached comparisons")


if __name__=="__main__":
    main()
