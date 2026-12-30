"""Verify the inverse layout, every prompt route, four/eight branches and resets."""
from pathlib import Path
from contextlib import ExitStack
from hashlib import sha256
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from one_scan import ONE,ROOT,inventory,digest,check
from sampler_boundary import cases,stop_case
from fork_client import process,ask,OFF
from peer_check import PANEL

LIVE="one_current/branch_pick_generate"
DUMP="one_current/branch_pick_dump"
STAMP=ONE/"verified.json"


def pins():
    paths=sorted(p for p in ONE.iterdir() if p.name!="verified.json")
    check(all(not p.is_symlink() and p.is_file() for p in paths),"independent files")
    return {p.name:digest(p) for p in paths}


def verify_bytes(items):
    import numpy as np
    a=np.memmap(ROOT/"data.bin",mode="r",dtype="<u2")
    b=np.memmap(ONE/"data.bin",mode="r",dtype="<u2")
    check(a.size==b.size and list(ONE.glob("*.bin"))==[ONE/"data.bin"],"one weight file")
    cursor=0
    for m,k,off,_ in sorted(items,key=lambda t:t[2]):
        start=off//2
        check(start>=cursor and np.array_equal(a[cursor:start],b[cursor:start]),"non-panel bytes")
        cursor=start+m*k
        raw=a[start:cursor].reshape(m,k)
        packed=b[start:cursor].reshape(m//8,k,8)
        check(np.array_equal(raw,packed.transpose(0,2,1).reshape(m,k)),"weight mismatch")
    check(np.array_equal(a[cursor:],b[cursor:]),"trailing bytes")
    print("verified all",a.nbytes,"bytes including gaps and embedding")


def main():
    _,items,_=inventory()
    verify_bytes(items)
    panel=json.loads(PANEL.read_text())
    fixed=panel["branches"]
    prefix=fixed[0][0]+fixed[4][0]
    rows=[(prefix[:n],b,1) for n,b in ((1,4),(2,8),(3,4),(4,8),(5,4),(8,8),(9,8),(16,4),
          (17,4),(32,8),(33,8),(48,4),(56,8),(60,4))]
    rows.extend(fixed[i] for i in (0,1,2,4,5,6))
    rows.extend((ids,8,4) for _,ids,_ in panel["rows"][10:])
    fresh=cases(4)+cases(8)
    rows+=fresh
    count=0
    with ExitStack() as stack:
        ref,one,live=[stack.enter_context(process(s)) for s in ("panel_dump",DUMP,LIVE)]
        for i,row in enumerate(rows):
            ids,b,k=row
            def compare(eos,expected=None):
                refout,_,a=ask(ref,*row,eos,dump=True)
                got,_,z=ask(one,*row,eos,dump=True)
                check(got==refout and (expected is None or got==expected),"response "+str(i))
                if a!=z:
                    j=next(j for j,(x,y) in enumerate(zip(a,z)) if x!=y)
                    p=next(p for p,(x,y) in enumerate(zip(a[j],z[j])) if x!=y)
                    raise ValueError(f"snapshot request {i} branch {j} byte {p}")
                check(ask(live,*row,eos)[0]==got,"generation drift")
                print("exact",i,len(ids),b,k,eos,[len(t) for _,_,t in got],
                      sha256(b"".join(sha256(f).digest() for f in a)).hexdigest())
                return got
            gold=compare(OFF)
            count+=b
            if i>=len(rows)-len(fresh):
                compare(*stop_case(gold,k))
                count+=b
                check(ask(live,*row)[0]==gold,"restart")
    files=pins()
    STAMP.write_text(json.dumps(dict(files=files,fresh=fresh),sort_keys=True)+"\n")
    print("PASS exact snapshots",count,"files",len(files),"proof",digest(STAMP))


if __name__=="__main__":
    main()
