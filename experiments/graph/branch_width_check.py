"""E405. Compare complete held-out snapshots to the chosen program and to E400."""
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import json
import struct
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from branch_matrix_check import errors
from branch_width_link import verify
from fork_client import ROOT,OFF,ask,process,digest,check
from peer_check import PANEL


def main():
    proof=verify()
    print("E404",proof)
    held=json.loads(PANEL.read_text())["rows"][10:]
    check(len(held)==8,"held cases")
    maxima=[0.]*6
    counts={4:0,8:0}
    mixed=0
    with ExitStack() as stack:
        audits={m:stack.enter_context(process(m+"_dump")) for m in
                ("branch_width","branch_mm","branch_reg","depth")}
        live=stack.enter_context(process("branch_width_generate"))
        for i,(_,ids,goal) in enumerate(held):
            def compare(b,stop):
                choice="branch_reg" if b==4 else "branch_mm"
                out,_,frames=ask(audits["branch_width"],ids,b,4,stop,dump=True)
                values,_,parent=ask(audits[choice],ids,b,4,stop,dump=True)
                check(values==out and frames==parent,"changed selected program")
                del parent
                gold,_,base=ask(audits["depth"],ids,b,4,stop,dump=True)
                check(gold==out and ask(live,ids,b,4,stop)[0]==out,"token or score drift")
                if b==4:
                    check(frames==base,"exact register path changed")
                else:
                    for x,y in zip(base,frames,strict=True):
                        maxima[:]=map(max,maxima,errors(x,y))
                counts[b]+=b
                print("held",i,b,stop,[len(t) for _,_,t in out],
                      "first frame",sha256(frames[0]).hexdigest())
                return out
            narrow=compare(4,OFF)
            wide=compare(8,OFF)
            check(wide[:4]==narrow and [wide[0][0],*wide[0][2]]==goal[:5],"width drift")
            if i in (0,1,6,7):
                b=4 if i%2 else 8
                roots={r for r,_,_ in wide}
                eos=next((x for _,_,seq in wide[:b] for x in seq[:-1] if x not in roots),wide[0][0])
                mixed+=int(len({len(t) for _,_,t in compare(b,eos)})>1)
                check(ask(live,ids,4,4)[0]==narrow,"stop or width leaked into restart")
        check(mixed>=2,"mixed stops")
    for n,b,k,error in ((32,3,4,"depth width"),(33,8,4,"fork bounds"),(15,4,0,"fork bounds")):
        r=subprocess.run([ROOT/"branch_width_generate"],input=struct.pack("<4I",n,b,k,OFF),
                         capture_output=True,timeout=60)
        check(r.returncode==1 and error in r.stderr.decode(),"unexpected acceptance")
    result=dict(base=proof,workers={f:digest(ROOT/f) for f in ("branch_width_dump","branch_width_generate")})
    path=ROOT/"branch_width_verified.json"
    path.write_text(json.dumps(result,sort_keys=True)+"\n")
    print("max relative and absolute errors by bank and logits",maxima)
    print("PASS selected frames",counts,"mixed",mixed,"proof",digest(path))


if __name__=="__main__":
    main()
