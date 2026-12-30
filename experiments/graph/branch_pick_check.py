"""E406. Validate both state banks, final scores, stop masking and reset."""
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import json
import struct
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from branch_meter_link import proof
from fork_client import process,ROOT,check,ask,digest,OFF
from peer_check import PANEL


def main():
    parent=proof()
    panel=json.loads(PANEL.read_text())
    rows=[panel["branches"][i] for i in (0,1,3,5,4,7)]
    rows.extend((ids,4 if i%2 else 8,4) for i,(_,ids,_) in enumerate(panel["rows"][10:]))
    count=mixed=metered=0
    with ExitStack() as stack:
        ref,pick,live,meter=[stack.enter_context(process(name)) for name in
                             ("branch_width_dump","branch_pick_dump","branch_pick_generate","branch_meter_dump")]
        for i,(ids,b,k) in enumerate(rows):
            def compare(eos):
                nonlocal count,metered
                expected,_,base=ask(ref,ids,b,k,eos,dump=True)
                actual,_,frames=ask(pick,ids,b,k,eos,dump=True)
                check(expected==actual and base==frames,"selector frames")
                check(ask(live,ids,b,k,eos)[0]==expected,"live outputs")
                if k>1 and metered<6:
                    out,_,snap=ask(meter,ids,b,k,eos,dump=True)
                    check(out==expected and snap==base,"meter changed state")
                    metered+=1
                count+=b
                print("verified",i,len(ids),b,k,eos,[len(t) for _,_,t in actual],
                      sha256(b"".join(sha256(frame).digest() for frame in frames)).hexdigest())
                return expected
            gold=compare(OFF)
            if k>1:
                roots={r for r,_,_ in gold}
                stop=next((t for _,_,s in gold for t in s[:-1] if t not in roots),None)
                if stop is not None:
                    mixed+=int(len({len(s) for _,_,s in compare(stop)})>1)
                    check(ask(live,ids,b,k)[0]==gold,"stop leaked into restart")
            if i==0:
                compare(gold[0][0])
    check(mixed>=4 and metered==6,"coverage")
    for n,b,k,error in ((32,3,4,"depth width"),(33,8,4,"fork bounds"),(15,4,0,"fork bounds")):
        r=subprocess.run([ROOT/"branch_pick_generate"],input=struct.pack("<4I",n,b,k,OFF),
                         capture_output=True,timeout=60)
        check(r.returncode==1 and error in r.stderr.decode(),"invalid request")
    workers={f:digest(ROOT/f) for f in ("branch_pick_dump","branch_pick_generate",
                                        "branch_pick0.archive","branch_pick1.archive")}
    path=ROOT/"branch_pick_verified.json"
    path.write_text(json.dumps(dict(base=parent,workers=workers),sort_keys=True)+"\n")
    print("PASS",count,"exact branch snapshots",mixed,"mixed",metered,"meter checks",digest(path))


if __name__=="__main__":
    main()
