"""E402. Measure useful work before building a GPU-wide stop gate."""
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from fork_client import ROOT,OFF,process,ask,digest,check
from lean_check import proof
from depth_check import inputs,pins

EOS=248044
# Freeze the natural panel independently of any search for a stop condition.
HELD=(
    "Q: How many sides does a triangle have?\nA:",
    "The last train left at midnight. In the morning",
    "def magnitude(x, y):\n    return",
    "Translate to French: Good evening.\n",
    "The End.\n\nCopyright 2010. All rights reserved.",
    "三角形的内角和是",
    "Order 782 has shipped. Thank you for your business!",
    "Complete the equation: 9 * 7 =",
)
# Diagnostic prefixes only. Find a non-root token common to all continuations.
PROBES=("1, 2, 3, 4, 5,","a, b, c, d, e,","0 1 2 3 4 5","red\nblue\ngreen\n",
        "Jan, Feb, Mar, Apr,","Monday, Tuesday, Wednesday,","1. Apple\n2. Orange\n3.",
        "A: Yes.\nB: No.\nA:", "3 + 4 = 7\n5 + 2 =", "One. Two. Three. Four.",
        "x = [1, 2, 3,","The colors are red, blue, green,")


def controls():
    old=inputs()
    check(pins()==json.loads((ROOT/"depth_verified.json").read_text())["pins"],"E400 drift")
    check(proof()==json.loads((ROOT/"lean_verified.json").read_text())["pins"],"E401 drift")
    return old


def lengths(values):
    return [len(x[2]) for x in values]


def common(values,k):
    roots={v[0] for v in values}
    seq=[x[2] for x in values]
    candidates=set.intersection(*(set(t[:-1]) for t in seq))-roots
    return min(((max(t.index(v)+1 for t in seq),v) for v in candidates),default=(k,OFF))


def main():
    from tokenizers import Tokenizer
    old=controls()
    tokenizer=Tokenizer.from_file("models/qwen35/tokenizer.json")
    check(tokenizer.token_to_id("<|endoftext|>")==EOS,"EOS drift")
    def encode(text):return tokenizer.encode(text,add_special_tokens=False).ids
    rows=[]
    with process("lean_generate") as worker:
        def record(group,ids,b,k,stop):
            gold=ask(worker,ids,b,k,stop)[0]
            ns=lengths(gold)
            print(group,len(ids),b,k,"stop",stop,"lengths",ns,"useful",sum(ns),
                  "scheduled",b*k,"after last",b*(k-max(ns)))
            rows.append(dict(group=group,ids=ids,b=b,k=k,stop=stop,gold=gold))
            return gold
        for i,text in enumerate(HELD):
            ids=encode(text)
            b=4 if i<4 else 8
            record("natural",ids,b,min(12,(64-len(ids))//b),EOS)
        for idx in (0,1):
            ids,b,k=old[idx]
            values=record("fixed",ids,b,k,OFF)
            roots={x[0] for x in values}
            stop=next(v for _,_,t in values for v in t[:-1] if v not in roots)
            ns=lengths(record("stagger",ids,b,k,stop))
            check(min(ns)<max(ns)==k,"need a surviving row")
        found=[]
        for text in PROBES:
            ids=encode(text)
            k=min(12,(64-len(ids))//4)
            values=ask(worker,ids,4,k)[0]
            level,stop=common(values,k)
            print("probe",repr(text),"common level",level,"of",k,"stop",stop)
            if level<k:found.append((level/k,level,stop,ids,k,values))
        # Cover immediate, intermediate and late group stops selected by depth,
        # independently of the timings. The natural panel above stays fixed.
        for target in (1,5,9):
            _,level,stop,ids,k,values=next(v for v in found if v[1]==target)
            gold=record("all",ids,4,k,stop)
            check(max(lengths(gold))==level and
                  gold==[(v,s,t[:t.index(stop)+1]) for v,s,t in values],"all-stop fixture")
            record("matched",ids,4,k,OFF)
    path=ROOT/"halt_panel.json"
    path.write_text(json.dumps(rows,sort_keys=True)+"\n")
    print("panel",digest(path))
    print("PASS natural, fixed, staggered and all-stopped E401 references")


if __name__=="__main__":
    main()
