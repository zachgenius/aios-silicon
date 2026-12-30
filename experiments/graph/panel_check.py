"""Check packed workers against unmodified E406 before benchmarking."""
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from sampler_boundary import cases,stop_case
from peer_sampler import inputs,STAMP,digest,check
from fork_client import ask,ROOT,process,OFF

PROOF=ROOT/"panel_verified.json"


def pins():
    names=["panel_generate","panel_dump","panel.bin","panel_image.inc",
           "branch_pick_verified.json","panel_probe.json"]
    names.extend(f"panel{j}.{ext}" for j in range(3) for ext in ("archive","metallib"))
    return {name:digest(ROOT/name) for name in names}


def main():
    panel,stamp=inputs()
    check(stamp==json.loads(STAMP.read_text()),"baseline drift")
    fresh=cases(8)
    rows=[panel["branches"][i] for i in (0,4,1,5)]
    rows.extend((ids,8,4) for _,ids,_ in panel["rows"][10:])
    rows.extend(fresh)
    count=0
    with ExitStack() as stack:
        ref,candidate,live=[stack.enter_context(process(name)) for name in
                            ("branch_pick_dump","panel_dump","panel_generate")]
        for i,row in enumerate(rows):
            ids,b,k=row
            def compare(eos,expected=None):
                refout,_,a=ask(ref,*row,eos,dump=True)
                got,_,z=ask(candidate,*row,eos,dump=True)
                check(refout==got and a==z and (expected is None or refout==expected),"layout drift")
                check(ask(live,*row,eos)[0]==refout,"live response")
                print("exact",i,len(ids),b,k,eos,[len(s) for _,_,s in got],
                      sha256(b"".join(sha256(f).digest() for f in a)).hexdigest())
                return refout
            gold=compare(OFF)
            count+=b
            if i>=len(rows)-len(fresh):
                compare(*stop_case(gold,k))
                count+=b
                check(ask(live,*row)[0]==gold,"reset")
    PROOF.write_text(json.dumps(dict(workers=pins(),fresh=fresh),sort_keys=True)+"\n")
    print("PASS exact branch snapshots",count,"proof",digest(PROOF))


if __name__=="__main__":
    main()
