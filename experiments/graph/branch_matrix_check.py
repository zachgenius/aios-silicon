"""E404. Separate exact E399-style reuse from reassociated matrix products."""
from contextlib import ExitStack
from pathlib import Path
import json
import struct
import subprocess
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from fork_client import ROOT,OFF,ask,process,check,digest,BANK,SPEC
from depth_check import inputs,pins
from branch_matrix_link import MODES
from peer_check import PANEL,INDEX


def errors(a,b):
    # Both state banks use aligned FP32 fields with a few exact int64 counters.
    pos=0
    for field in SPEC["outputs"]:
        if not field["state"]:
            continue
        n=field["bytes"]
        if field["dtype"]=="int64":
            for start in (pos,BANK+pos):
                check(a[start:start+n]==b[start:start+n],"counter")
        else:
            check(field["dtype"]=="float32","state precision")
        pos+=(n+255)//256*256
    check(pos==BANK,"bank layout")
    x,y=(np.frombuffer(s,dtype="<f4") for s in (a,b))
    cut=BANK//4
    report=[]
    for region in (slice(0,cut),slice(cut,2*cut),slice(2*cut,None)):
        v=x[region]
        delta=y[region]-v
        norm=lambda z:float(np.einsum("i,i->",z,z))**0.5
        relative=norm(delta)/max(norm(v),1e-12)
        peak=float(np.max(np.abs(delta)))
        check(np.isfinite(peak) and relative<0.005,f"numeric drift {relative} {peak}")
        report.extend([relative,peak])
    return report


def main():
    data=inputs()
    ref=json.loads((ROOT/"depth_verified.json").read_text())
    check(pins()==ref["pins"],"E400 drift")
    panel=json.loads(PANEL.read_text())
    check([list(data[i]) for i in INDEX]==panel["branches"],"branch inputs")
    for mode in MODES:
        for n,b,k,error in ((32,3,4,"depth width"),(33,8,4,"fork bounds"),(15,4,0,"fork bounds")):
            r=subprocess.run([ROOT/(mode+"_generate")],input=struct.pack("<4I",n,b,k,OFF),
                             capture_output=True,timeout=60)
            check(r.returncode==1 and error in r.stderr.decode(),"unsupported request")
    maximum=np.zeros(6)
    mixed=frames=0
    with ExitStack() as stack:
        audit={m:stack.enter_context(process(m+"_dump")) for m in ("depth",*MODES)}
        live={m:stack.enter_context(process(m+"_generate")) for m in MODES}
        for i,(ids,b,k) in enumerate(data):
            def compare(stop):
                nonlocal frames,maximum
                gold,_,base=ask(audit["depth"],ids,b,k,stop,dump=True)
                for mode in MODES:
                    out,_,current=ask(audit[mode],ids,b,k,stop,dump=True)
                    check(out==gold,f"IDs {mode} {i} {stop} {out} vs {gold}")
                    check(ask(live[mode],ids,b,k,stop)[0]==gold,"production drift")
                    for x,y in zip(base,current,strict=True):
                        if mode=="branch_reg":
                            check(x==y,"register path changed state or logits")
                        else:
                            maximum=np.maximum(maximum,errors(x,y))
                    del current
                frames+=b
                print("verified",i,len(ids),b,k,stop,[len(t) for _,_,t in gold],
                      "max relative and absolute by bank and logits",maximum.tolist())
                return gold
            gold=compare(OFF)
            check([list(v) for v in gold]==ref["reference"][i],"reference drift")
            if k>1:
                roots={r for r,_,_ in gold}
                stop=next((t for _,_,s in gold for t in s[:-1] if t not in roots),gold[0][2][0])
                mixed+=int(len({len(s) for _,_,s in compare(stop)})>1)
                for m,p in live.items():
                    check(ask(p,ids,b,k)[0]==gold,"reset "+m)
            if i==0:
                compare(gold[0][0])
        check(mixed>=2,"mixed stops")
    proof={f:digest(ROOT/f) for f in ["depth_verified.json"]+
           [m+s for m in MODES for s in (".inc",".json","_generate","_dump")]}
    p=ROOT/"branch_matrix_verified.json"
    p.write_text(json.dumps(dict(panel=digest(PANEL),proof=proof),sort_keys=True)+"\n")
    print("PASS",frames,"frames per variant",mixed,"mixed, exact register, reassociated matrix",digest(p))


if __name__=="__main__":
    main()
