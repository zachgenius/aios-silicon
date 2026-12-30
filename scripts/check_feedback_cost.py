"""Relink temporary Linux diagnostics without changing the trusted package."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from check_attention import metadata, require, run
from check_scale_cost import stage, peak_mode, TIMER

COLUMNS=["striped","row_major","vocabulary","scores","values","publisher_wait","steps","dispatches"]
TILES=[(8,1),(128,1),(512,1),(2048,1),(32,32),(512,1)]
DECODE=[(8,1),(1,32),(512,1),(512,32),(1,32)]
REVIEW=[(8,1),(1,32),(128,1),(512,1),(512,32),(2048,1),(512,1)]
MODES={"review":("stock","balanced","close"),"profile":("stock","timer"),"tiles":("stock","24","30"),
       "decode":("stock","heads","linear","both")}


def instrument(work,insert,text,vocab):
    insert("team.hpp","namespace team {",TIMER.replace("[5]","[8]")+"\nnamespace team {")
    insert("team.hpp","    for(unsigned i=1;i<participants;i++)wait_for(done[i],generation);",
           """    Sample wait_timer(5);
    profile_ticks[7][0]++;
    for(unsigned i=1;i<participants;i++)wait_for(done[i],generation);""")
    # Time the single-position functions only. Tiled prefill can reuse
    # these in its final suffix, so reset at the first feedback step.
    path=work/"freestanding/guest.cpp"
    body=path.read_text()
    key="            evaluate(m,&error,pos+1>=r.n);"
    require(body.count(key)==1,"missing evaluator")
    path.write_text(body.replace(key,"""            if(pos==r.n)for(auto& counter:profile_ticks)counter[0]=0;
            profile_ticks[6][0]++;
"""+key))
    insert("host.cpp","        infer(r,arena);","""        extern unsigned long long profile_ticks[8][8];
        std::memset(profile_ticks,0,sizeof(profile_ticks));
        infer(r,arena);
        std::fprintf(stderr,"ticks");
        for(auto& row:profile_ticks)std::fprintf(stderr," %llu",row[0]);
        std::fputc('\\n',stderr);""")
    lines=text.splitlines()
    found=set()
    for j,line in enumerate(lines):
        if not line.startswith("static __attribute__((noinline)) void fn"):
            continue
        if "panel_project<" in line:
            k=0
        elif "=dot<" in line:
            k=2 if f"parallel_rows<{vocab}>" in line else 1
        elif "key_scores<" in line:
            k=3
        elif "normalized_values<" in line:
            k=4
        else:
            continue
        found.add(k)
        lines[j]=line.replace("{",f"{{Sample sample({k});",1)
    require(found==set(range(5)),"feedback profile coverage")
    return "\n".join(lines)+"\n"


def candidate(work,pkg,mode,info):
    work.mkdir()
    bm,insert=stage(work,pkg)
    text=(pkg/"program.inc").read_text()
    if mode=="timer":
        text=instrument(work,insert,text,info["vocab"])
    if mode in ("24","30"):
        require(text.count("constexpr uint promptWidth=32;")==1,"expected tile")
        text=text.replace("constexpr uint promptWidth=32;",f"constexpr uint promptWidth={mode};")
    if mode in ("balanced","close"):
        insert("tile.hpp","constexpr uint panel=N<3072 || K>2048?2:4;",
               "constexpr uint panel=K>=4096?1:(N>=1024 && K<=2048?4:2);")
        insert("tile.hpp","constexpr uint offset=4*panel*Distance;",
               "constexpr uint offset=4*panel;")
        if mode=="close":
            insert("tile.hpp","Distance?(Striped?2:3):0","Distance?3:0")
    if mode in ("heads","both","balanced","close"):
        def heads(m):
            dispatch=f"attention_heads<{m[1]}>([&](uint i){{{m[2]}}});"
            if mode in ("balanced","close"):
                return "if(c[0]>=256){"+dispatch+"}else{"+m[0]+"}"
            return dispatch
        text,n=re.subn(r"for\(uint i=0;i<(\d+);\+\+i\)\{(uint live=[^{}]*(?:key_scores|normalized_values)<[^{}]*)\}",heads,text)
        require(n==2,"expected two decode attention loops")
    if mode in ("linear","both"):
        # Test a four-row AVX-512 feedback kernel for the remaining
        # row-major BF16 matrices including the vocabulary head.
        def linear(m):
            n,k=map(int,m.groups())
            require(n%16==0 and k%16==0,"feedback shape")
            return f"panel_project<{n},{k},false,0>(1,pa,pb,dst);"
        text,n=re.subn(r"parallel_rows<(\d+)>\(\[&\]\(uint i\)\{o\[i\]=dot<(\d+)>\(a\+\(i/\1\)\*\2,b.p\+\(i%\1\)\*\2\);\}\);",linear,text)
        require(n>=2,"missing row-major kernel")
    (work/"program.inc").write_text(text)
    subprocess.run([bm/"native.sh",work,work/"native","avx512f",peak_mode(pkg)],check=True)
    return work/"native/host"


def placement(pkg):
    info=metadata(pkg)
    require(info["capacity"]==2048 and info["vocab"]>=30000 and info["projection"]=="zen5"
            and peak_mode(pkg)=="avx512-prefill","requires E725 AVX-512F prefill package")
    pools=[[0,1,2,3],[0,1,8,9]]
    initial=os.sched_getaffinity(0)
    require(all(set(p)<=initial for p in pools),"restricted CPU affinity")
    caches=[(Path(f"/sys/devices/system/cpu/cpu{c}/cache/index3/shared_cpu_list")).read_text().strip()
            for c in (0,1,2,3,8,9)]
    require(len(set(caches[:4]))==len(set(caches[4:]))==1 and caches[0]!=caches[-1],"unexpected L3 domains")
    records=[[],[]]
    gold=None
    try:
        for i in [0,1,1,0]:
            os.sched_setaffinity(0,pools[i])
            require(os.sched_getaffinity(0)==set(pools[i]),"CPU placement")
            hashes,us=run(pkg,info,DECODE,4,replay=1)
            if gold is None:
                gold=hashes
            require(hashes==gold,"output drift across pools")
            records[i].append(us)
            print("checked",pools[i],us,flush=True)
    finally:
        os.sched_setaffinity(0,initial)
    print(json.dumps(dict(pools=pools,cache_domains=caches,cases=DECODE,sha256=gold,
                          program=info["program"],weights=info["files"]["data.bin"],samples_us=records)))


def measure(pkg,group):
    info=metadata(pkg)
    require(info["capacity"]==2048 and info["vocab"]>=30000 and info["projection"]=="zen5"
            and peak_mode(pkg)=="avx512-prefill","requires E725 AVX-512F prefill package")
    modes=MODES[group]
    cases={"tiles":TILES,"review":REVIEW}.get(group,DECODE)
    with tempfile.TemporaryDirectory() as td:
        bins=[pkg/"native/host"]+[candidate(Path(td)/mode,pkg,mode,info) for mode in modes[1:]]
        samples=[[] for _ in modes]
        hashes=None
        counters=[]
        for order in (range(len(modes)),reversed(range(len(modes)))):
            for i in order:
                ticks=[] if modes[i]=="timer" else None
                replay=cases.index(cases[-1])
                got,us=run(pkg,info,cases,4,counters=ticks,exe=bins[i],replay=replay)
                if hashes is None:
                    hashes=got
                require(got==hashes,"response drift")
                if ticks is not None:
                    require(len(ticks)==len(cases) and all(len(r)==len(COLUMNS) and r[6]==31
                            and r[7]>0 and min(r)>0 for r in (ticks[1],ticks[3],ticks[4])),"probe coverage")
                    counters.append(ticks)
                samples[i].append(us)
                print("checked",modes[i],us,flush=True)
    print(json.dumps(dict(modes=modes,cases=cases,samples_us=samples,sha256=hashes,
                          program=info["program"],weights=info["files"]["data.bin"],
                          counter_columns=COLUMNS if counters else [],ticks=counters)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("package",type=Path)
    parser.add_argument("group",choices=[*MODES,"placement"])
    args=parser.parse_args()
    if args.group=="placement":
        placement(args.package)
    else:
        measure(args.package,args.group)
