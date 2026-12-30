"""E394. Match natural prefixes and regenerate the continuation for each cut."""
from hashlib import sha256
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from held_check import check,digest,image,panel_data,pool
from hybrid_replay import EXE,run
from phase_build import verify_images

SIZES=(7,8,9,15,16,17)
SOURCES=("java","logic")


def data():
    verify_images()
    panel=panel_data()
    for p,h in ((EXE,"9d84bf72e36080c0376294f442f6753660f95a55dfb91d6c7eae2ffa58f4b7e2"),
                (image("narrow")/"sequence.inc","fd35e8dcb920ac07e17f428ce7a5d3e1e6e1eb81af9c09cd2a5db0ab53efac1f")):
        check(digest(p)==h,"drift "+p.name)
        print("pinned",p.name,h)
    prompts={name:ids for name,ids,_ in panel["held"] if len(ids)>=max(SIZES)}
    check(tuple(prompts)==SOURCES,"natural prefixes")
    cuts=[(name,prompts[name][:n]) for name in SOURCES for n in SIZES]
    gold=run([(ids,33,64,0xffffffff) for _,ids in cuts])
    cases=[(name,ids,out) for (name,ids),(out,_,_) in zip(cuts,gold,strict=True)]
    check(len({tuple(ids) for _,ids,_ in cases})==12,"duplicate prefix")
    h=sha256(json.dumps(cases,separators=(",",":")).encode()).hexdigest()
    check(h=="7c62702644168944b29b5d554f133d24ef2970cdd0b75bfc4e02d2c16ed7e42d","prefix panel drift")
    print("prefix panel",h)
    return dict(panel,held=cases)


def request(issue,panel,i,k):
    return issue(0,i,len(panel["held"][i][1]),k,held=True)


if __name__=="__main__":
    panel=data()
    for mode in ("base","llama"):
        with pool(panel,[mode]) as issue:
            for i,(name,ids,_) in enumerate(panel["held"]):
                for k in (1,33):
                    request(issue,panel,i,k)
                print("verified",mode,name,len(ids))
    print("PASS matched prefixes, 1 and 33 greedy IDs, routes and request counts")
