"""Review the compiler pair experiment at the prompt and launch levels."""
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from prefix_review import check,load,validate


def launches(r):
    modes=("base","paired","llama")
    shift=r//2
    rotated=modes[shift:]+modes[:shift]
    return rotated[::-1] if r%2 else rotated


def report(rows):
    d=validate(rows,launches)
    for label,ns in (("width 8",(7,8)),("width 16",(9,15,16)),("control",(17,))):
        for k in (1,33):
            groups=[[d[r,p,n,k] for p in range(2) for n in ns] for r in range(6)]
            v=sum(groups,[])
            print(label,k,"client ms base paired llama",
                  *[round(median(x[m][0] for x in v),5) for m in launches(0)])
            for other in ("base","llama"):
                diff=[x["paired"][0]-x[other][0] for x in v]
                ratios=[100*(x["paired"][0]/x[other][0]-1) for x in v]
                rounds=[median(x["paired"][0]-x[other][0] for x in g) for g in groups]
                print("paired minus",other,"ms",round(median(diff),5),"%",round(median(ratios),4),
                      "wins",sum(t<0 for t in diff),"of",len(v),"rounds",*[round(t,4) for t in rounds])
    print("pressure",sorted({x[k]["pressure"] for x in rows for k in ("before","after")}),
          "swapouts",rows[-1]["after"]["swapouts"]-rows[0]["before"]["swapouts"])


if __name__=="__main__":
    check(len(sys.argv)>1,"supply trace paths")
    for path in sys.argv[1:]:report(load(path,launches))
