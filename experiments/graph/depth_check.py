"""E400. Exact comparison of private banks, final logits and independent stops."""
from hashlib import sha256
from pathlib import Path
import json
import struct
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from fork_client import ROOT,OFF,ask,process,check,digest
from rank_check import cases
from sibling_check import panel,hashes

SHAPES=((32,8,4),(15,4,8),(47,4,4),(48,8,1),(1,4,15),(7,8,7),(56,8,1))


def inputs():
    panel()
    check(hashes()==json.loads((ROOT/"sibling_verified.json").read_text())["hashes"],"E399 drift")
    data=cases()
    return [(data[j]["prefix"][:n],b,k) for j in (5,11) for n,b,k in SHAPES]


def pins():
    return {f:digest(ROOT/f) for f in ("sibling_verified.json","depth.inc","depth.json",
                                      "depth_dump","depth_generate")}


def snapshot(p,ids,b,k,eos):
    values,_,frames=ask(p,ids,b,k,eos,dump=True)
    return values,[sha256(frame).hexdigest() for frame in frames]


def main():
    requests=inputs()
    reference=[]
    mixed=0
    with process("rank_dump") as ref,process("depth_dump") as audit,process("depth_generate") as live:
        for i,(ids,b,k) in enumerate(requests):
            def compare(eos):
                gold,frames=snapshot(ref,ids,b,k,eos)
                actual,current=snapshot(audit,ids,b,k,eos)
                check(actual==gold,f"root, score or suffix {i} {eos}: {actual} vs {gold}")
                check(current==frames,f"changed snapshots {i} {eos}: "+
                      str([j for j in range(b) if current[j]!=frames[j]]))
                check(ask(live,ids,b,k,eos)[0]==gold,"production drift")
                print("verified",len(ids),b,k,"stop",eos,"lengths",[len(t) for _,_,t in gold],
                      "frames",sha256("".join(frames).encode()).hexdigest())
                return gold
            gold=compare(OFF)
            if k>1:
                # Stop a branch while others advance. Prefer a stop that
                # leaves the ranked roots unchanged.
                roots={j for j,_,_ in gold}
                stop=next((t for _,_,seq in gold for t in seq[:-1] if t not in roots),gold[0][2][0])
                stopped=compare(stop)
                lengths=[len(row[2]) for row in stopped]
                mixed+=int(min(lengths)<max(lengths))
                check(ask(live,ids,b,k)[0]==gold,"restart after EOS")
            if i==0:
                shifted=compare(gold[0][0])
                check([v[0] for v in shifted[:-1]]==[v[0] for v in gold[1:]],"root exclusion")
            reference.append(gold)
    check(mixed>=2,"no mixed early exits")
    for n,b,k,error in ((32,2,4,"depth width"),(33,8,4,"fork bounds"),(15,4,0,"fork bounds")):
        r=subprocess.run([ROOT/"depth_generate"],input=struct.pack("<4I",n,b,k,OFF),
                         capture_output=True,timeout=60)
        check(r.returncode==1 and error in r.stderr.decode(),"unsupported request")
    path=ROOT/"depth_verified.json"
    path.write_text(json.dumps(dict(pins=pins(),reference=reference),sort_keys=True)+"\n")
    print("panel",digest(path),"mixed",mixed)
    print("PASS exact E398 siblings, logits, state, stop isolation, reset and rejection")


if __name__=="__main__":
    main()
