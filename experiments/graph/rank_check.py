"""Compare autonomous selection with an independently ranked prefix and E397."""
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from fork_client import ROOT,OFF,check,ask,process,digest


def cases():
    report=json.loads((ROOT/"fork_verified.json").read_text())
    for name,h in report["hashes"].items():
        check(digest(ROOT/name)==h,"E397 drift "+name)
    return report["cases"]


def pins():
    return {name:digest(ROOT/name) for name in
            ("fork_verified.json","rank_dump","rank_generate","fork_rank.archive","fork_rank.metallib")}


if __name__=="__main__":
    tests=cases()
    with process("fork_dump") as ref,process("rank_dump") as debug,process("rank_generate") as live:
        for x in tests:
            ids,choices,k=x["prefix"],x["choices"],x["k"]
            b=len(choices)
            explicit,_,frames=ask(ref,ids,choices,k,dump=True)
            auto,_,actual=ask(debug,ids,b,k,dump=True)
            check([t for _,t in explicit]==x["expected"] and frames==actual,"branch snapshots")
            check(auto==[(j,s,t) for j,(s,t) in zip(choices,explicit,strict=True)],"rank or score")
            check(ask(live,ids,b,k)[0]==auto,"production worker")
            if b>=2:
                # Excluding the winner must shift all remaining roots by one.
                stop=choices[0]
                shifted=ask(live,ids,b-1,k,stop)[0]
                goals=[(i,s,t[:t.index(stop)+1] if stop in t else t) for i,s,t in auto[1:]]
                check(shifted==goals,"nonterminal root filter")
                terminal=auto[0][2][0]
                stopped=ask(live,ids,b,k,terminal)[0]
                check(any(len(t)<k for _,_,t in stopped) or k==1 or terminal in choices,"early exit")
                for i,s,t in stopped:
                    check(terminal not in t[:-1] and (len(t)==k or t[-1]==terminal),"local stop")
            print("matched",len(ids),b,k,"top",choices,"IDs",sum(len(t) for _,_,t in auto))
            del frames,actual
    manifest=pins()
    (ROOT/"rank_verified.json").write_text(json.dumps(manifest,sort_keys=True)+"\n")
    print("pins",manifest)
    print("PASS all selected IDs, scores, output IDs, exact branch snapshots and local EOS")
