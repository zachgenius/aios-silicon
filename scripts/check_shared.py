"""Isolate head scheduling and KV group sizes in a trusted Linux package."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile

from check_attention import metadata, panel, require, run

BM = Path(__file__).resolve().parents[1]/"experiments"/"baremetal"


def relink(pkg, dest, source, k, v):
    require(k in (1,2,4,8) and v in (1,2,3,4,6,8),"invalid group")
    dest.mkdir()
    for name in ("guest.json","layout.h","data.bin"):
        (dest/name).symlink_to((pkg/name).resolve())
    counts = []
    for op,n in (("scores",k),("values",v)):
        source,count = re.subn(r"(shared_"+op+r"<\d+,\d+,promptStride/4,)\d+>",
                               lambda m:m[1]+str(n)+">",source)
        counts.append(count)
    require(counts[0]==counts[1]>0,"unpaired compiled groups")
    (dest/"program.inc").write_text(source)
    subprocess.run([BM/"native.sh",dest,dest/"native","avx512f"],check=True)
    return hashlib.sha256(source.encode()).hexdigest()


def measure(old,pkg,choices,rounds):
    a,b = metadata(old),metadata(pkg)
    require(a.get("attention")=="fused" and b.get("attention")=="shared" and
            a["capacity"]==2048 and a["vocab"]>=30000 and a["prompt_tile"]==32 and
            a.get("projection")=="register" and a["files"]["data.bin"]==b["files"]["data.bin"] and
            all(a[k]==b[k] for k in ("source","capacity","vocab","prompt_tile","projection")),
            "expected matching fused and shared packages")
    cases = panel(2048)
    samples = [[] for _ in range(len(choices)+1)]
    programs = [a["program"]]
    with tempfile.TemporaryDirectory() as tmp:
        paths = [old]
        for i,(k,v) in enumerate(choices):
            d = Path(tmp)/str(i)
            programs.append(relink(pkg,d,(pkg/"program.inc").read_text(),k,v))
            paths.append(d)
        expected = None
        for r in range(rounds):
            order = range(len(paths))
            for j in (order if r==0 else reversed(order)):
                hashes,us = run(paths[j],a,cases,4)
                if expected is None:
                    expected = hashes
                require(hashes==expected,"changed response bytes")
                print("checked",j,us,flush=True)
                samples[j].append(us)
        print(json.dumps(dict(capacity=2048,threads=4,cases=cases,groups=choices,programs=programs,
                              weights=a["files"]["data.bin"],samples_us=samples,sha256=expected)))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("control",type=Path)
    cli.add_argument("package",type=Path)
    cli.add_argument("groups",nargs="+",help="key,value for each relink")
    cli.add_argument("--rounds",type=int,choices=(1,2),default=1)
    args = cli.parse_args()
    measure(args.control,args.package,[tuple(map(int,s.split(","))) for s in args.groups],args.rounds)
