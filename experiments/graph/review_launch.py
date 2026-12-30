"""Recheck the launch factorial and shared prompt deployment from saved traces."""
from statistics import median
from review_cached import audit,require
from review_binding import read


def compare(rows,n,left,right):
    def samples(name):
        return [list(map(float,f[4:])) for s in rows if (f:=s.split())[:2]==["trial",str(n)] and f[3]==name]
    values=[[y-x for x,y in zip(a,b,strict=True)] for a,b in zip(samples(left),samples(right),strict=True)]
    med=[median(v) for v in zip(*values)]
    wins=[sum(x>0 for x in v) for v in zip(*values)]
    line,=[s.split("GPU ")[1].split() for s in rows if s.startswith(f"{n} {left} vs {right} median savings")]
    require(all(abs(float(x)-y)<.00052 for x,y in zip(line[:4],med,strict=True)) and
            line[4]=="wins" and list(map(int,line[5:]))==wins,"paired intervals")
    # The external harness records a zero sentinel for unobserved GPU time.
    dims=3 if right=="llama" else 4
    print(n,left,"vs",right,"savings",*[round(x,3) for x in med[:dims]],"wins",*wins[:dims])


def main():
    machine,gate,run,build,timing,smoke=map(read,("e295-audit","e296-check","e297-time",
                                                  "e298-mixed","e299-time","e300-smoke"))
    require(len([s for s in machine if s.startswith("projection ")])==5 and
            any(s.startswith("PASS 712 calls 196 products 28 paired") for s in machine),"ABI")
    hosts=lambda rows,tag:{s.split()[1]:s.split()[2] for s in rows if s.startswith(tag+" ")}
    built=hosts(gate,"host")
    a,b=hosts(run,"worker"),hosts(timing,"worker")
    require(len(built)==4 and all(a[k]==v for k,v in built.items()),"factorial identities")
    require(a["direct"]==b["direct"] and any(s.startswith("worker "+b["mixed"]) for s in build)
            and "single "+b["p128q256"] in timing,"mixed identities")
    exact=next(s.split() for s in gate if s.startswith("exact 4096 "))
    require(any(s.startswith("exact [4096] 32 "+exact[3]+" "+exact[4]+" state ") for s in build),"4K scores")
    require(all(f"fixture 4096 32 {exact[3]}" in t for t in (run,timing)),"4K fixture")
    require(any(s.startswith("PASS fallback build") for s in smoke),"fallback")
    for n in (4096,512):
        audit(run,"trial",n,list(a),pick="p128q256")
        for left,right in (("p64q32","p128q32"),("p64q256","p128q256"),("p128q256","p128q32"),
                           ("p64q256","p64q32"),("p64q256","direct")):
            compare(run,n,left,right)
    for n in (4096,320,64,512):
        audit(timing,"trial",n,list(b),pick="mixed")
        for key in b:
            if key!="mixed":compare(timing,n,"mixed",key)
    print("PASS matched programs, identities, fixtures, ordered pairs, medians, wins and rates")


if __name__=="__main__":main()
