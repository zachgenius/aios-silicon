"""Audit the standalone compiler comparisons without an installed model."""
from pathlib import Path
import re
from review_cached import audit,require


def read(name):
    path=Path("results/2026-12-25-"+name+".txt")
    rows=path.read_text().splitlines()
    require("Clean working tree" in rows and rows[-1]=="Suite exit=0" and
            re.fullmatch(r"Source [0-9a-f]{40}",rows[1]),name)
    return rows


def main():
    plan,build,oracle,base,tile,width=map(read,("e288-plan","e289-build","e290-check","e291-time",
                                              "e292-tile","e293-width"))
    bindings=lambda lines:[s for s in lines if s.startswith("bindings ")]
    require(len(bindings(plan))==2 and bindings(plan)==bindings(build),"binding identity")
    for name in ("quantized","decoder"):
        values=[s.split() for s in oracle if s.startswith(name+" ") and " relative L2 " in s]
        total=sum(int(s[2]) for s in values)
        require(len(values)==9 and total==32 and all(s[2]==s[-1] for s in values),"oracle greedy")
        worst=[max(float(s[i]) for s in values) for i in (-4,-3)]
        require(max(worst)<1e-4,"oracle errors")
        require(any(s.startswith(f"PASS {name} 32 rows ") and "27 EOS cases" in s for s in oracle),"stops")
        print(name,total,"rows, worst score and KV relative L2",*worst)
    require([int(s.split()[1]) for s in oracle if s.startswith("control ") and
             "byte equality True" in s]==[513,4096],"score check")
    require([int(s.split()[1]) for s in oracle if s.startswith("active ")]==[513,520,4096,4127],"KV coverage")
    require("PASS full vocabulary and active state against linked control" in oracle,"long")
    require("PASS CLI build, complete rows, active state, EOS and missing archives" in tile,"second width")
    fixtures=lambda rows:{s for s in rows if s.startswith("fixture ")}
    require(len(fixtures(base))==3 and fixtures(base)==fixtures(width),"matched IDs")
    workers=lambda rows:{s.split()[1]:s.split()[2] for s in rows if s.startswith("worker ")}
    a,b=workers(base),workers(width)
    require(a["direct"]==b["direct"] and a["bound"]==b["bound"] and
            any(s.startswith("decoder "+a["bound"]) for s in oracle) and
            any(s.startswith("built ") and b["bound64"] in s for s in tile),"worker identity")
    for n in (64,512,4096):
        audit(base,"trial",n,("selected","direct","bound","llama"),pick="bound")
        audit(width,"trial",n,("direct","bound","bound64"),pick="bound64")
    print("PASS graph identities, source errors, active state, worker hashes, paired medians and histories")


if __name__=="__main__":main()
