"""Compare the E402 gate against E400 state and E401 exact trajectories."""
from pathlib import Path
import json
import struct
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from halt_panel import controls,lengths,EOS
from depth_check import snapshot
from fork_client import ROOT,OFF,ask,process,check,digest


def pins():
    return {f:digest(ROOT/f) for f in ("lean_verified.json","halt_panel.json",
            "halt_dump","halt_generate","halt.archive","halt.metallib")}


def panel():
    controls()
    return json.loads((ROOT/"halt_panel.json").read_text())


def main():
    rows=panel()
    with process("depth_dump") as ref,process("halt_dump") as audit,process("halt_generate") as live:
        # Lead with a skipped tail, then a full request at identical shape.
        for i in [12,13,*range(12),*range(14,len(rows)),12]:
            x=rows[i]
            ids,b,k,stop=x["ids"],x["b"],x["k"],x["stop"]
            expected,frames=snapshot(ref,ids,b,k,stop)
            actual,got=snapshot(audit,ids,b,k,stop)
            check([list(v) for v in expected]==x["gold"],"E400/E401 drift")
            check(actual==expected and frames==got,"scores, state or token drift "+str(i))
            check(ask(live,ids,b,k,stop)[0]==expected,"production drift")
            ns=lengths(expected)
            print("matched",i,x["group"],"lengths",ns,"useful",sum(ns),
                  "issued",b*max(ns),"scheduled",b*k)
        # Both parities, maximum depth, one-level shallow route and root exclusion.
        old=controls()
        for i in (4,5,6,0):
            ids,b,k=old[i]
            stop=ask(live,ids,b,k)[0][0][0]
            gold,frames=snapshot(ref,ids,b,k,stop)
            got,current=snapshot(audit,ids,b,k,stop)
            check(got==gold and frames==current and ask(live,ids,b,k,stop)[0]==gold,"edge")
            print("edge",len(ids),b,k,"excluded",stop,"lengths",lengths(gold))
    for n,b,k,error in ((1,3,1,"depth width"),(33,8,4,"fork bounds"),(1,4,0,"fork bounds")):
        r=subprocess.run([ROOT/"halt_generate"],input=struct.pack("<4I",n,b,k,OFF),
                         capture_output=True,timeout=60)
        check(r.returncode==1 and error in r.stderr.decode(),"unsupported request")
    path=ROOT/"halt_verified.json"
    path.write_text(json.dumps(pins(),sort_keys=True)+"\n")
    print("verified",digest(path))
    print("PASS exact trajectories, prefix logits, private banks, scores, ranges and request reset")


if __name__=="__main__":
    main()
