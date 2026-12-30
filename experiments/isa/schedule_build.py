"""E184. Select exact tile variants offline, then specialize the linked graph."""
from collections import Counter,defaultdict
from pathlib import Path
from statistics import median
import subprocess
import tempfile
import math
from precision_build import GRAPH,folder,schedule,check,digest

OPTIONS=("squareFragments","wideFragments","tallFragments","splitK")


def choose(lines):
    check("Clean working tree" in lines and lines[-1]=="Suite exit=0","trace")
    data=defaultdict(lambda:defaultdict(list))
    exact={}
    for line in lines:
        if line.startswith("check "):
            _,m,k,count,name,diff,scalar,flag=line.split()
            key=int(m),int(k),name
            check(key not in exact and float(diff)<1e-4 and float(scalar)<1e-4,"numeric")
            exact[key]=flag=="exact=1"
        if line.startswith("trial "):
            _,m,k,j,name,ms=line.split()
            samples=data[int(m),int(k)][name]
            check(len(samples)==int(j) and math.isfinite(float(ms)) and float(ms)>0,"trial")
            samples.append(float(ms))
    choices={}
    for (m,k),series in data.items():
        check(set(series)==set(OPTIONS) and all(len(t)==12 for t in series.values()),"coverage")
        base=series[OPTIONS[0]]
        eligible=[0]
        for index,name in enumerate(OPTIONS):
            times=series[name]
            wins=sum(a<b for a,b in zip(times,base))
            ratio=median(a/b for a,b in zip(times,base))
            print("shape",m,k,name,"ms",median(times),"ratio",ratio,"wins",wins)
            # Only single-dispatch, bit-exact layouts can replace the stock product.
            if index in (1,2) and exact[m,k,name] and wins>=10 and ratio<=0.95:
                eligible.append(index)
        best=min(eligible,key=lambda i:median(series[OPTIONS[i]]))
        choices[m,k]=best
        print("choice",m,k,OPTIONS[best])
    return choices


def main():
    from single_verify import invoke
    from attention_verify import prompt
    from precision_verify import cases
    from perf_window import idle_required
    idle_required()
    base=folder("single32")
    path=Path("build/isa/isa-split-shapes.log")
    choices=choose(path.read_text().splitlines())
    shapes=schedule(base)
    check(set(choices)=={(m,k) for m,k,_,_ in shapes},"shape set")
    root=Path(tempfile.mkdtemp(prefix="scheduled-",dir="build/isa")).resolve()
    for p in base.iterdir():
        if p.name in ("manifest.json","data.bin") or p.suffix in (".inc",".archive",".metallib"):
            (root/p.name).hardlink_to(p)
    for name in OPTIONS[:3]:
        entry=name+".archive"
        check((base/entry).read_bytes()==(folder("split")/entry).read_bytes(),"measured pipeline")
        print(entry,digest((base/entry).read_bytes()))
    code="""#include <array>
constexpr auto projectionLayout=[]{
    std::array<unsigned,size(tileOps)> layout{};
    for(unsigned j=0;j<size(tileOps);j++){
        auto a=tileOps[j];
        if(a.op!=5)continue;
"""
    counts=Counter()
    for m,k,count,_ in shapes:
        idx=choices[m,k]
        counts[idx]+=count
        code+=f"        if(a.x=={m} && a.y=={k})layout[j]={idx};\n"
    code+="    }\n    return layout;\n}();\n"
    (root/"schedule.inc").write_text(code)
    print("schedule",*[counts[i] for i in range(3)],digest(code.encode()))
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-ffp-contract=off","-fobjc-arc","-Wl,-dead_strip",
        "-DAIOS_STRICT_WINDOW","-DAIOS_ONLINE","-DAIOS_SINGLE","-DAIOS_SCHEDULED",
        "-framework","Metal","-framework","Foundation","-iquote",root,GRAPH/"window.mm","-o",root/"window"],
        check=True,timeout=90)
    width=int(Path("build/isa/segment-choice").read_text())
    print("width",width,"host",digest((root/"window").read_bytes()))
    for tests,k in ((cases(),4),([prompt(4096)],64)):
        ref=invoke(base,width,32,tests,k)
        got=invoke(root,width,32,tests,k)
        check(got.tobytes()==ref.tobytes(),"schedule drift")
    Path("build/isa/scheduled").write_text(str(root)+"\n")
    (root/"counts.txt").write_text("schedule "+" ".join(str(counts[i]) for i in range(3))+"\n")
    print("PASS exact 52 boundary rows and 64 long rows versus the selected single-row path")


if __name__=="__main__":
    main()
