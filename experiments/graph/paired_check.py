"""E395. Verify bindings, untouched capacities and exact state before timing."""
from pathlib import Path
import json
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from prefix_check import data,check,image,digest
from phase_check import audit
from hybrid_replay import link,packet,run
from short_audit import read
from resident_latency import PINS


def ports(code):
    mask,offsets=code[2].split(",{")
    check(mask=="0","paired state binding")
    return [None if s=="SIZE_MAX" else int(s) for s in offsets.rstrip("}").split(",")]


def commands():
    original=read("narrow")
    candidate=read("paired")
    for n,base in original.items():
        merged=candidate[n]
        i=pairs=0
        for cmd in merged:
            if cmd==base[i]:
                i+=1
                continue
            check(n in (8,16) and i+1<len(base),"change outside pair")
            a,b=base[i:i+2]
            x,y=ports(a),ports(b)
            check(x[0]==y[0] and all(p[j] is None for p in (x,y) for j in (2,3,5,6,7)),
                  "independent inputs")
            check(ports(cmd)==[x[0],x[1],y[1],None,x[4],y[4],None,None] and
                  cmd[1]==a[1]+b[1] and a[1]%128==b[1]%128==0,"changed bindings or width")
            pairs+=1
            i+=2
        check(i==len(base) and pairs==(41 if n in (8,16) else 0),"pair count")
        print("capacity",n,"original",len(base)+2,"candidate",len(merged)+2,"pairs",pairs)


def pin():
    root=image("paired")
    return {name:digest(root/name) for name in ("sequence.inc","sequence.json","generate","dump")}


def validated():
    manifest=pin()
    check(manifest==json.loads((image("paired")/"verified.json").read_text()),"unverified image")
    PINS["paired"]=manifest["generate"]


if __name__=="__main__":
    panel=data()
    root=image("paired")
    commands()
    for dump in (True,False):
        link(root,scheduled=True,tile=True,sequence=True,step=True,audit=dump,dump=dump)
    disabled=0xffffffff
    rows=[(ids,k,disabled,gold[:k]) for _,ids,gold in panel["held"] for k in (1,33)]
    # Unrelated content at every affected length, plus full-length feedback,
    # EOS at two positions, and reuse of the initial prompt after other work.
    extra=[]
    for i,(_,ids,gold) in enumerate(panel[6,59]):
        full=ids+gold
        extra.extend((full[:n],5,64,disabled) for n in range(5,17) if n%2==i)
        extra.append((full[:8],57,64,disabled))
        extra.append((full[:16],10,64,full[16+2*i]))
    ref=run(extra)
    rows.extend((ids,k,stop,out) for (ids,k,_,stop),(out,_,_) in zip(extra,ref,strict=True))
    rows.append(rows[0])
    check(len(rows)==41 and [len(rows[i][3]) for i in (31,39)]==[1,3],"stop coverage")
    original=audit("narrow","base",rows)
    check(audit("paired","base",rows)==original,"state or scores changed")
    binary=root/"generate"
    tested=run([(ids,k,64,stop) for ids,k,stop,_ in rows],binary)
    check([out for out,_,_ in tested]==[r[3] for r in rows],"production IDs")
    for raw,msg in [(packet([4]*64,2),"request bounds"),(packet([4],1,0),"request bounds"),
                    (packet([3,248320],1),"token out of range"),(packet([4],1)[:-1],"truncated prompt"),
                    (packet([4],1)+packet([8],64,1),"submission limit")]:
        p=subprocess.run([binary],input=raw,capture_output=True,timeout=90)
        check(p.returncode==1 and msg in p.stderr.decode(),"missing rejection "+msg)
    meta=pin()
    print("verified",meta)
    (root/"verified.json").write_text(json.dumps(meta,sort_keys=True)+"\n")
    print("PASS all dispatch bindings, exact bank and score bytes, EOS, resets, IDs, five rejections")
