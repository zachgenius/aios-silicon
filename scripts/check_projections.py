"""Replay the trusted E646 BF16 projection list with isolated cost controls."""
import argparse
import json
from pathlib import Path
import re
import statistics
import subprocess
import tempfile

from check_source_capture import metadata, require

BM=Path(__file__).resolve().parents[1]/"experiments"/"baremetal"


def spans(pkg):
    info=metadata(pkg)
    require(info["program"]=="87d34e755250457fa1f0c9183be080326f0ef0c7516bcacf4a714322ef553b02"
            and info["files"]["data.bin"]=="daeac59d9328ba4ac7a81c6249630698f203b0da8ff2c81be57bc4569e504ada",
            "expected E646 Qwen3 BF16 program, capacity 128 and prompt tile 4")
    src=(pkg/"program.inc").read_text()
    shapes={fn:(int(n),int(k)) for fn,n,k in re.findall(
        r"^static .*?void (fn\d+)\(.*?parallel_rows<(\d+)>.*?dot<(\d+)>",src,re.M)}
    calls=re.findall(r"^    (?:if\(score\))?(fn\d+)\(m\+\d+,m\+(\d+),m\+\d+,err\);",src,re.M)
    jobs=[(*shapes[fn],int(offset)) for fn,offset in calls if fn in shapes]
    require(len(jobs)==197 and sum(n*k*2 for n,k,_ in jobs)==1191968768,"matrix spans")
    end=0
    for n,k,offset in sorted(jobs,key=lambda j:j[2]):
        require(k in (1024,2048,3072) and n%4==0 and offset%2==0 and offset>=end,"geometry")
        end=offset+n*k*2
    require(end<=(pkg/"data.bin").stat().st_size,"bounds")
    return jobs


def review(pkg,threads):
    jobs=spans(pkg)
    with tempfile.TemporaryDirectory() as d:
        root=Path(d)
        (root/"spans.inc").write_text("".join(f"{{{n},{k},{o//2}}},\n" for n,k,o in jobs))
        exe=root/"replay"
        subprocess.run(["g++","-std=c++20","-O3","-pthread","-mavx2","-mfma","-mf16c",
                        "-DAIOS_AVX2","-fno-strict-aliasing","-ffp-contract=off","-I",root,
                        BM/"projection_replay.cpp","-o",exe],check=True)
        raw=subprocess.check_output([exe,pkg/"data.bin",str(threads)],text=True,timeout=180)
    times={}
    for line in raw.splitlines():
        name,ns=line.split()
        times.setdefault(name,[]).append(int(ns))
    require(len(times)==9 and all(len(v)==9 and min(v)>0 for v in times.values()),"samples")
    print(json.dumps(dict(threads=threads,projections=len(jobs),rows=sum(n for n,_,_ in jobs),
                          median_ms={k:statistics.median(v)/1e6 for k,v in times.items()},
                          samples_ns=times,exact=True)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("package",type=Path)
    parser.add_argument("--threads",type=int,choices=[1,2,4],default=4)
    args=parser.parse_args()
    review(args.package,args.threads)
