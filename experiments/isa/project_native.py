"""Compare device code, not archive IDs, before interpreting the loop-hint timings."""
from image import entry
from project_screen import ROOT,IMAGE,KEY,digest,check
from pathlib import Path


def main():
    root=ROOT.read_text().strip()
    for name,path in [("stock",IMAGE)]+[(x,Path(root).parent/x) for x in ("unroll1","unroll4","rows4","quad","stripe")]:
        raw=(path/(KEY+".archive")).read_bytes()
        span=192 if name in ("quad","stripe") else 128
        pos,body=entry(raw,span)
        setup=raw[pos-span:pos]
        print(name,"archive",digest(raw),"setup",digest(setup),"main",len(body),digest(body))
        if name=="stock":
            original=body
            base=setup
        elif name.startswith("unroll"):
            check(body==original and setup==base,"compiler responded differently on this build")
        else:
            check(body!=original,"expected a distinct traversal")
    print("PASS identical setup and main for both hints, distinct traversals versus stock")


if __name__=="__main__":
    main()
