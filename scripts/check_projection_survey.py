"""Measure E719 projection shapes on a Linux AVX-512F CPU."""
import argparse
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import tempfile

from check_scale import metadata, require

BM=Path(__file__).resolve().parents[1]/"experiments/baremetal"
MODES=["stock","linear","striped","expanded","compact","both","no_fold","unrolled"]


STREAM=["stock","linear","ahead","later","streamed","striped","stripe_ahead","stripe_later"]


PANELS=["selected","p1d1","p1d2","p2d1","p2d2","p4d1","p8d1","locality"]


def survey(pkg,stream=False,panels=False):
    stream=stream or panels
    info=metadata(pkg)
    require(info["projection"]==("zen5" if panels else "register") and info["attention"]=="shared" and info["prompt_tile"]==32,
            "expected shared prefill with matching projection schedule")
    require("avx512f" in Path("/proc/cpuinfo").read_text().split(),"requires AVX-512F")
    text=(pkg/"program.inc").read_text()
    stride=int(re.search(r"constexpr size_t promptStride=(\d+);",text)[1])
    jobs=re.findall(r"project<(\d+),(\d+),false,4,(\d+)>\(active,m\+\d+\+0\*promptStride,m\+(\d+),",text)
    if panels:
        matches=re.findall(r"panel_project<(\d+),(\d+),(true|false),([12])>\(active,m\+\d+\+0\*promptStride,m\+(\d+),",text)
        require(len(matches)==text.count(">(active,m+") and matches,"unknown lookahead layout")
        jobs=[(n,k,"2",off) for n,k,_,_,off in matches]
    else:
        require(len(jobs)==text.count("project<"),"unknown projection layout")
    require(0<stride<=1<<20 and jobs,"survey geometry")
    weights=(pkg/"data.bin").stat().st_size
    shapes={}
    for row in jobs:
        n,k,p,offset=map(int,row)
        require(p in (2,4) and offset%2==0 and k%32==0 and n%(4*p)==0 and 0<n*k<=32<<20
                and offset+2*n*k<=weights and 4*max(n,k)<=stride,"survey bounds")
        shapes.setdefault((n,k),(p,offset))
    modes=PANELS if panels else STREAM if stream else MODES
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        (root/"shapes.inc").write_text("".join(f"trial<{n},{k},{p}>(f,{off});\n"
                                                for (n,k),(p,off) in shapes.items()))
        flags=[]
        if stream:
            flags=["-DSTREAM",f"-DSHAPES={len(shapes)}"]
            (root/"shapes.inc").write_text("".join(
                f"job<{n},{k},{p}>({list(shapes).index((n,k))},{off//2}),\n"
                for n,k,p,off in (map(int,row) for row in jobs)))
        if panels:
            flags.append("-DLOOKAHEAD")
            (root/"shapes.inc").write_text("".join(
                f"job<{n},{k},{s},{d}>({list(shapes).index((int(n),int(k)))},{int(off)//2}),\n"
                for n,k,s,d,off in matches))
        exe=root/"survey"
        subprocess.run(["g++","-std=c++20","-O3","-pthread","-mavx512f","-mf16c","-mfma",
                        "-ffp-contract=off","-fno-strict-aliasing","-DAIOS_AVX2","-DAIOS_ZMM",
                        *flags,"-DAIOS_PANELS","-DAIOS_REGISTER_FOLD",f"-DSTRIDE={stride}","-I",root,
                        BM/"projection_survey.cpp","-o",exe],check=True)
        out=subprocess.check_output([exe,pkg/"data.bin"],timeout=240,text=True)
    samples={f"{n}x{k}":{m:[] for m in modes} for n,k in shapes}
    for row in out.splitlines():
        if stream:
            i,*ns=map(int,row.split())
            require(0<=i<len(modes) and len(ns)==len(samples) and min(ns)>0,"stream sample")
            for times,t in zip(samples.values(),ns):
                times[modes[i]].append(t)
            continue
        n,k,r,i,ns=map(int,row.split())
        times=samples[f"{n}x{k}"][MODES[i]]
        require(len(times)==r and ns>0,"invalid trial")
        times.append(ns)
    for shape,times in samples.items():
        require(all(len(v)==len(MODES) for v in times.values()),"incomplete trial")
        print(shape,{key:round(median(v)/1000,1) for key,v in times.items()})
    print(json.dumps(dict(program=info["program"],weights=info["files"]["data.bin"],
                          stride=stride,modes=modes,samples_ns=samples)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("package",type=Path)
    parser.add_argument("--stream",action="store_true")
    parser.add_argument("--panels",action="store_true")
    args=parser.parse_args()
    survey(args.package,args.stream,args.panels)
