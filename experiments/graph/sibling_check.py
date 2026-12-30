"""E399. Compare whole private banks and scores against E398 before timing."""
from hashlib import sha256
from pathlib import Path
import json
import os
import struct
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from rank_check import cases,pins
from fork_client import ROOT,OFF,ask,process,check,digest

MODES=("rank","shared","separate")
LENGTHS=(48,15,32,47,1,56)


def panel():
    refs=cases()
    check(json.loads((ROOT/"rank_verified.json").read_text())==pins(),"E398 drift")
    return [refs[j]["prefix"][:n] for j in (5,11) for n in LENGTHS]


def hashes():
    return {f:digest(ROOT/f) for f in ["sibling.json","sibling.inc","rank_verified.json"]+
            [k+"_"+s for k in MODES for s in ("generate","dump")]}


def main():
    prompts=panel()
    reference=[]
    os.environ.pop("AIOS_REVERSE_ROWS",None)
    for mode in (*MODES,"reverse"):
        if mode=="reverse":
            os.environ["AIOS_REVERSE_ROWS"]="1"
        name="shared" if mode=="reverse" else mode
        with process(name+"_dump") as audit,process(name+"_generate") as live:
            for i,ids in enumerate(prompts):
                result,_,frames=ask(audit,ids,8,1,dump=True)
                snapshots=[sha256(frame).hexdigest() for frame in frames]
                del frames
                check(ask(live,ids,8,1)[0]==result,"production mismatch")
                if i%6==0:
                    stop=result[0][0]
                    shifted=ask(live,ids,8,1,stop)[0]
                    check(shifted[:7]==result[1:] and stop not in [x[0] for x in shifted],"root EOS")
                    check(ask(live,ids,8,1)[0]==result,"restart")
                if mode=="rank":
                    reference.append(dict(values=result,frames=snapshots))
                item=reference[i]
                check(result==item["values"],f"{mode} outputs {i}")
                check(snapshots==item["frames"],f"{mode} states or scores {i}")
                print("matched",mode,i,len(ids),sha256("".join(snapshots).encode()).hexdigest())
    for n,b,k,error in ((56,7,1,"sibling shape"),(48,8,2,"sibling shape"),(57,8,1,"fork bounds")):
        r=subprocess.run([ROOT/"shared_generate"],input=struct.pack("<4I",n,b,k,OFF),
                         capture_output=True,timeout=60)
        check(r.returncode==1 and error in r.stderr.decode(),"unsupported request")
    proof=dict(hashes=hashes(),reference=reference)
    path=ROOT/"sibling_verified.json"
    path.write_text(json.dumps(proof,sort_keys=True)+"\n")
    print("panel",digest(path))
    print("PASS E398 IDs, scores, both banks, reverse placement, stop filter, restart and rejection")


if __name__=="__main__":
    main()
