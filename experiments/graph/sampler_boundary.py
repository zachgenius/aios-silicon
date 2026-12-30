"""E407. Fresh maximum-depth cases, masked rows and reset at exactly 64 positions."""
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from peer_sampler import BINARY,STAMP,inputs,check,grouped,worker,digest
from fork_client import ask,process,OFF

TEXT={
    4:["The old compass points","A copper wire carries",
       "The violin player paused","Winter winds blew across"],
    8:["The old compass points toward the magnetic pole","The current flows through a long copper wire",
       "Winter winds blew across the frozen mountain lake","Under the old bridge a small river flows"],
}


def cases(b):
    from tokenizers import Tokenizer
    path=Path("models/qwen35/tokenizer.json")
    print("tokenizer",digest(path))
    t=Tokenizer.from_file(str(path))
    rows=[]
    for text in TEXT[b]:
        ids=t.encode(text,add_special_tokens=False).ids
        check(len(ids)==b,"tokenization")
        rows.append((ids,b,64//b-1))
    return rows


def stop_case(gold,k):
    roots={x for x,_,_ in gold}
    # Choose one internal token and predict each first stop independently.
    for i in range(k//2,k-1):
        for _,_,s in gold:
            eos=s[i]
            if eos in roots:
                continue
            out=[(r,v,t[:t.index(eos)+1] if eos in t else t) for r,v,t in gold]
            lengths={len(t) for _,_,t in out}
            if k in lengths and any(k//2<n<k for n in lengths):
                return eos,out
    raise ValueError("missing late mixed stop")


def main():
    _,stamp=inputs()
    check(stamp==json.loads(STAMP.read_text()),"proof")
    exact=total=frames=0
    with ExitStack() as stack:
        base,pick,live=[stack.enter_context(process(s)) for s in
                        ("branch_width_dump","branch_pick_dump","branch_pick_generate")]
        for b in (4,8):
            with worker("backend",b,binary=BINARY) as peer,worker("default",b) as host:
                for ids,_,k in cases(b):
                    row=(ids,b,k)
                    check(len(ids)+b*k==64,"budget")
                    gold=ask(live,*row)[0]
                    ext=grouped(peer,"backend",row)[0]
                    check(ext==grouped(host,"default",row)[0],"peer drift")
                    matches=[(r,t)==(x,u) for (r,_,t),(x,_,u) in zip(gold,ext,strict=True)]
                    exact+=sum(matches)
                    total+=len(matches)
                    print("boundary",b,k,ids,"peer matches",sum(matches))
                    for ok,(r,_,t),(x,_,u) in zip(matches,gold,ext):
                        if not ok:
                            print("divergence",r,t,x,u)
                    for eos,expected in ((OFF,gold),stop_case(gold,k)):
                        ref,_,a=ask(base,*row,eos,dump=True)
                        out,_,z=ask(pick,*row,eos,dump=True)
                        check(ref==out==expected and a==z,"snapshot mismatch")
                        check(ask(live,*row,eos)[0]==expected,"generation mismatch")
                        frames+=len(z)
                        print("state",eos,[len(s) for _,_,s in expected],
                              sha256(b"".join(sha256(f).digest() for f in z)).hexdigest())
                        del a,z
                    check(ask(live,*row)[0]==gold,"leaked stop")
    print("PASS E405 state",frames,"peer agreement",exact,total)


if __name__=="__main__":
    main()
