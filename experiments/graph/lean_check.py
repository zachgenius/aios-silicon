"""E401. Exercise shared prefix, width changes, in-place updates and stopped rows."""
from hashlib import sha256
from pathlib import Path
import json
import struct
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from depth_check import inputs,pins,snapshot
from fork_client import ROOT,OFF,ask,process,check,digest

FRESH=(
    (15,4,8,"A copper wire warms slowly as the current rises. Explain how the change in resistance affects power."),
    (32,8,4,"Write a function that merges two sorted lists of integers while keeping duplicates in their original order. "
            "Then explain the running time for the worst possible inputs and give a short example."),
    (48,8,1,"A ship leaves the harbor before dawn. The crew sees a lighthouse to the east and a line of storm clouds "
            "on the horizon. They have fuel for only two more hours. The captain turns to the navigator and asks "
            "which route would bring them home safely."),
    (21,4,1,"Find the smallest positive integer that leaves remainder two when divided by five and remainder three when divided by seven.")
)


def proof():
    return {f:digest(ROOT/f) for f in ("depth_verified.json","lean.inc","lean.json","lean_dump","lean_generate")}


def main():
    from tokenizers import Tokenizer
    old=inputs()
    check(pins()==json.loads((ROOT/"depth_verified.json").read_text())["pins"],"E400 drift")
    path=Path("models/qwen35/tokenizer.json")
    tokenizer=Tokenizer.from_file(str(path))
    print("tokenizer",digest(path))
    fresh=[]
    for n,b,k,text in FRESH:
        ids=tokenizer.encode(text,add_special_tokens=False).ids[:n]
        check(len(ids)==n,"short fresh prompt")
        print("new",n,b,k,ids)
        fresh.append((ids,b,k))
    # Same prompts at different widths. Revisit both physical prefix parities.
    tests=[old[0],old[1],old[3],*fresh,old[4],old[5],old[9],old[13],old[8],old[7],
           (fresh[1][0],4,1),(fresh[1][0],4,4),old[0]]
    checked=[]
    mixed=0
    with process("depth_dump") as ref,process("lean_dump") as audit,process("lean_generate") as live:
        for i,(ids,b,k) in enumerate(tests):
            def compare(stop):
                values,frames=snapshot(ref,ids,b,k,stop)
                got, actual=snapshot(audit,ids,b,k,stop)
                check(got==values,f"root, score or suffix {i} {stop}: {got} vs {values}")
                check(actual==frames,f"changed snapshots {i} {stop}: "+
                      str([j for j in range(b) if frames[j]!=actual[j]]))
                check(ask(live,ids,b,k,stop)[0]==values,"production mismatch")
                print("verified",i,len(ids),b,k,"stop",stop,"lengths",[len(v[2]) for v in values],
                      "frames",sha256("".join(frames).encode()).hexdigest())
                return values
            gold=compare(OFF)
            checked.append(dict(ids=ids,b=b,k=k,gold=gold))
            if k>1:
                roots={v[0] for v in gold}
                stop=next((t for _,_,seq in gold for t in seq[:-1] if t not in roots),gold[0][2][0])
                stopped=compare(stop)
                mixed+=int(len({len(v[2]) for v in stopped})>1)
                check(ask(live,ids,b,k)[0]==gold,"restart")
            if i==0:compare(gold[0][0])
    check(mixed>=4 and checked[0]==checked[-1],"mixed exits or width reset")
    for n,b,k,error in ((32,3,4,"depth width"),(33,8,4,"fork bounds"),(15,4,0,"fork bounds")):
        r=subprocess.run([ROOT/"lean_generate"],input=struct.pack("<4I",n,b,k,OFF),
                         capture_output=True,timeout=60)
        check(r.returncode==1 and error in r.stderr.decode(),"unsupported request")
    out=ROOT/"lean_verified.json"
    out.write_text(json.dumps(dict(pins=proof(),cases=checked),sort_keys=True)+"\n")
    print("panel",digest(out),"mixed",mixed)
    print("PASS E400 IDs, scores, banks, alternating widths, EOS, restart and invalid requests")


if __name__=="__main__":
    main()
