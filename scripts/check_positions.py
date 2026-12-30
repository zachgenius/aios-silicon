"""Relink a trusted register-scheduled BF16 Linux package to test prompt-axis kernels."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from check_attention import metadata, panel, require, run
from check_scale import PREFIX
from compare import request_abi

BM = Path(__file__).resolve().parents[1]/"experiments"/"baremetal"
REPORT = """
        extern unsigned long long position_stats[6];
        std::memset(position_stats,0,sizeof(position_stats));
        infer(r,arena);
        std::fprintf(stderr,"counts");
        for(auto t:position_stats)std::fprintf(stderr," %llu",t);
        std::fputc('\\n',stderr);
"""


def build(root, pkg, shapes, mode, paired):
    bm = root/"baremetal"
    bm.mkdir(parents=True)
    fs = root/"freestanding"
    fs.mkdir()
    for f in ("guest.cpp","request.h"):
        shutil.copy2(BM.parent/"freestanding"/f,fs)
    for f in ("team.hpp","attention.hpp","x86.hpp","native.sh","position_trial.hpp","paired_positions.hpp"):
        shutil.copy2(BM/f,bm)
    for name in ("data.bin","guest.json","layout.h","program.inc"):
        (root/name).symlink_to((pkg/name).resolve())
    host = (BM/"host.cpp").read_text()
    src = (BM/"tile.hpp").read_text()
    mark = "    auto weights=reinterpret_cast<const unsigned short*>(matrix);"
    require(src.count(mark)==1 and host.count("        infer(r,arena);")==1,"instrumentation drift")
    header = f"#define MAX_INPUT {max(k for n,k in shapes)}\n#define MAX_OUTPUT {max(n for n,k in shapes)}\n"
    header += f"#define PROFILE_POSITIONS {int(mode != 'timing')}\n"
    header += f"#define PAIR_POSITIONS {int(paired)}\n"
    header += '#include "position_trial.hpp"\n'
    if mode == "stream":
        injection = "if(active==32)position_trial<N,K,true>(x,weights,y);"
    else:
        injection = "if(active==32){position_trial<N,K,false>(x,weights,y);return;}"
    if mode != "timing":
        host = host.replace("        infer(r,arena);",REPORT)
    (bm/"host.cpp").write_text(host)
    (bm/"tile.hpp").write_text(header+src.replace(mark,mark+"\n    "+injection))
    subprocess.run([bm/"native.sh",root,root/"native","avx512f"],check=True,stdout=subprocess.DEVNULL)
    if mode=="timing":
        binary = subprocess.check_output(["objdump","-d",root/"native/engine.o"],text=True)
        require("lfence" not in binary,"position timing fences remain")
    return root


def probe(root,info,shapes,expected,inputs):
    abi = request_abi(info)
    payload = b"".join(abi.pack(n,1,0xffffffff,0,0,*PREFIX[:n],*([0]*(abi.size//4-5-n))) for n in inputs)
    p = subprocess.run([root/"native/host",root/"data.bin"],input=payload,
                       capture_output=True,env=dict(os.environ,AIOS_THREADS="4"),timeout=600,check=True)
    stride = abi.size+4*info["vocab"]
    lines = p.stderr.decode().splitlines()
    require(len(p.stdout)==len(inputs)*stride and len(lines)==2*len(inputs),"report size")
    samples = []
    for i,n in enumerate(inputs):
        digest = hashlib.sha256(p.stdout[i*stride:(i+1)*stride]).hexdigest()
        require(digest==expected[n],"instrumented response drift")
        tag,*values = lines[2*i].split()
        calls,pack,kernel,store,words,outputs = map(int,values)
        tiles = n//32
        require(tag=="counts" and calls==len(shapes)*tiles and words==sum(n*k for n,k in shapes)*tiles
                and outputs==sum(n*32 for n,k in shapes)*tiles and kernel>0,"projection coverage")
        samples.append([pack,kernel,store,int(lines[2*i+1])])
    return samples


def measure(pkg, rounds, quick, paired, timing_only):
    info = metadata(pkg)
    require(info.get("projection")=="register" and info.get("attention")=="fused" and
            info["prompt_tile"]==32 and info["capacity"]==2048 and info["vocab"]>=30000,"expected v0.10 fused")
    src = (pkg/"program.inc").read_text()
    shapes = [(int(n),int(k)) for n,k in re.findall(r"project<(\d+),(\d+),false,4,[24]>\(.*?NoBias\{\}\);",src)]
    require(len(shapes)==src.count("project<") and shapes and
            all(0<a<=16384 and a%16==0 for row in shapes for a in row),"unsupported projection")
    cases = [(8,1),(32,1),(128,1),(32,1)] if quick else panel(2048)
    inputs = [32,128] if quick else [32,128,2048]
    with tempfile.TemporaryDirectory() as tmp:
        base = Path(tmp)
        candidate = build(base/"timing",pkg,shapes,"timing",paired)
        groups = [[],[]]
        expected = None
        for r in range(rounds):
            for j in (r%2,1-r%2):
                hashes,us = run((pkg,candidate)[j],info,cases,4,replay=1 if quick else 2)
                if expected is None:
                    expected = hashes
                require(hashes==expected,"different scores or IDs")
                groups[j].append(us)
                print("checked",j,us,flush=True)
        gold = {n:v for (n,k),v in zip(cases,expected) if k==1}
        profile = {}
        for mode in (() if timing_only else ("probe","stream")):
            root = build(base/mode,pkg,shapes,mode,paired)
            profile[mode] = probe(root,info,shapes,gold,inputs)
            print(mode,profile[mode],flush=True)
        scratch = 32*4*sum(max(axis) for axis in zip(*shapes))
        print(json.dumps(dict(program=info["program"],weights=info["files"]["data.bin"],threads=4,
                              positions=2 if paired else 16,capacity=2048,cases=cases,sha256=expected,samples_us=groups,inputs=inputs,
                              profiles=profile,extra_bytes=scratch,products=len(shapes))))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("package",type=Path)
    cli.add_argument("--quick",action="store_true")
    cli.add_argument("--rounds",type=int,choices=(1,2,4),default=2)
    cli.add_argument("--paired",action="store_true")
    cli.add_argument("--timing-only",action="store_true")
    args = cli.parse_args()
    measure(args.package,args.rounds,args.quick,args.paired,args.timing_only)
