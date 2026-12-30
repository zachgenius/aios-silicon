"""Distinguish synchronized tile time from individual worker costs on Linux x86."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from check_scale import PREFIX, metadata, require
from compare import request_abi

ROOT = Path(__file__).resolve().parents[1]
# The publisher measures complete dispatches, including barriers. Individual
# workers measure three operations *inside* the lane dispatch. These overlap.
TIMER = r"""
using Cycles = unsigned long long;
alignas(64) Cycles profile_ticks[5][8];
static inline Cycles sample_clock(){
    _mm_lfence();
    Cycles t=__rdtsc();
    _mm_lfence();
    return t;
}
struct Sample {
    unsigned kind;
    Cycles start;
    explicit Sample(unsigned k):kind(k),start(sample_clock()){}
    ~Sample(){
        auto elapsed=sample_clock()-start;
        __atomic_fetch_add(&profile_ticks[kind][0],elapsed,__ATOMIC_RELAXED);
    }
};
"""
REPORT = r"""
        extern unsigned long long profile_ticks[5][8];
        std::memset(profile_ticks,0,sizeof(profile_ticks));
        auto first=__builtin_ia32_rdtsc();
        infer(r,arena);
        auto ticks=__builtin_ia32_rdtsc()-first;
        std::fprintf(stderr,"ticks %llu",ticks);
        for(auto& row:profile_ticks)std::fprintf(stderr," %llu",row[0]);
        std::fputc('\n',stderr);
"""


def stage(work,pkg):
    for part,names in (("baremetal",["native.sh","x86.hpp","team.hpp","host.cpp","tile.hpp","attention.hpp","shared_attention.hpp","scale_peak.hpp","row_norm.hpp","prefill.hpp"]),
                       ("freestanding",["guest.cpp","request.h"])):
        (work/part).mkdir()
        for name in names:
            shutil.copy2(ROOT/"experiments"/part/name,work/part/name)
    for name in ("layout.h","guest.json"):
        shutil.copyfile(pkg/name,work/name)
    bm = work/"baremetal"
    def insert(name,before,after):
        path = bm/name
        body = path.read_text()
        require(body.count(before)==1, "unexpected "+name)
        path.write_text(body.replace(before,after))
    return bm,insert


def peak_mode(pkg):
    manifest = pkg/"aios.json"
    if not manifest.is_file():
        return "scalar"
    from hardware import attention_kernel
    return attention_kernel(json.loads(manifest.read_text()).get("profile") or {},"shared",
                            json.loads((pkg/"guest.json").read_text()).get("projection"))


def instrument(work,pkg,dispatch=False):
    bm,insert = stage(work,pkg)
    timer,report = TIMER,REPORT
    if dispatch:
        timer,report = (s.replace("profile_ticks[5]", "profile_ticks[8]") for s in (timer,report))
        # A control dispatch has the same team, context handoff and join,
        # with no projection work. Time it outside the real projection.
        insert("tile.hpp","unsigned char* dst,Bias bias){","""unsigned char* dst,Bias bias){
            {
                Sample empty(5);
                team::dispatch([](const void*,unsigned,unsigned){asm volatile("":::"memory");},src);
            }
            profile_ticks[6][0]++;
            profile_ticks[7][0]+=2ull*N*K*active;""")
    insert("team.hpp","#pragma once","#pragma once\n"+timer)
    for i,(name,signature) in enumerate((("tile.hpp","unsigned char* dst,Bias bias){"),
                                         ("team.hpp","unsigned* err,LaneFn fn){"))):
        if dispatch and i==0:
            signature="profile_ticks[7][0]+=2ull*N*K*active;"
        insert(name,signature,signature+f"Sample dispatch_timer({i});")
    insert("host.cpp","        infer(r,arena);",report)
    found = set()
    lines = (pkg/"program.inc").read_text().splitlines()
    for i,line in enumerate(lines):
        if "void fn" not in line or "uint* err){" not in line:
            continue
        if "uint live=uint(c[0])+1;" in line:
            kind = 3 if "dstRow" in line or "normalized_values<" in line else 2
        elif "float peak=-INFINITY,s=0;" in line:
            kind = 4
        else:
            continue
        found.add(kind)
        lines[i] = line.replace("uint* err){","uint* err){Sample operation_timer("+str(kind)+");")
    mode = metadata(pkg).get("attention")
    fused = mode in ("fused","shared")
    if mode=="shared":
        # Count actual worker time inside each shared head. The publisher's
        # lane counter no longer encloses attention in this schedule.
        for routine,kind in (("shared_scores",2),("shared_values",3)):
            hits=0
            for i,line in enumerate(lines):
                if "attention_heads<" in line and routine+"<" in line:
                    lines[i]=line.replace("(uint h){","(uint h){Sample worker_timer("+str(kind)+");")
                    hits+=1
            require(hits>0,"missing shared attention dispatch")
    require(found==({2,3} if fused else {2,3,4}),"expected emitted cache reads and softmax")
    (work/"program.inc").write_text("\n".join(lines)+"\n")
    subprocess.run([bm/"native.sh",work,work/"native","avx512f",peak_mode(pkg)],check=True)
    return work/"native/host"


def compare(old,pkg,work,dispatch=False):
    info = metadata(pkg)
    base = metadata(old)
    require(info.get("prompt_tile")==32 and base.get("prompt_tile",1) in (1,32)
            and (dispatch or base.get("attention","standard")=="standard") and
            info["capacity"]==2048 and info["vocab"]>=30000 and
            all(info[k]==base[k] for k in ("source","capacity","vocab")) and
            info["files"]["data.bin"]==base["files"]["data.bin"],"incompatible control")
    abi = request_abi(info)
    stride = abi.size+4*info["vocab"]
    cases = [(8,1),(1,8),(32,1),(512,1),(2048,1),(32,1)]
    frames = b"".join(abi.pack(n,k,0xffffffff,0,0,*PREFIX[:n],*([0]*(abi.size//4-5-n)))
                      for n,k in cases)
    bins = {"control":old/"native/host","candidate":pkg/"native/host","probe":instrument(work,pkg,dispatch)}
    expected = None
    times = {}
    for name,exe in bins.items():
        result = subprocess.run([exe,pkg/"data.bin"],input=frames,capture_output=True,
                                env=dict(os.environ,AIOS_THREADS="4"),check=True,timeout=600)
        rows = result.stdout
        require(len(rows)==len(cases)*stride,"response bytes")
        for j,(_,k) in enumerate(cases):
            require(abi.unpack_from(rows,j*stride)[3:5]==(k,0),"response status")
        require(rows[2*stride:3*stride]==rows[-stride:],"replay")
        if expected is None:
            expected = rows
        require(rows==expected,"full output mismatch "+name)
        log = result.stderr.decode().splitlines()
        times[name] = [int(v) for v in log if v.isdigit()]
        require(len(times[name])==len(cases),"missing timers")
        print("completed",name,times[name],flush=True)
    tick_rows = [list(map(int,v.split()[1:])) for v in log if v.startswith("ticks ")]
    require(len(tick_rows)==len(cases) and all(len(r)==(9 if dispatch else 6) and r[0]>0 for r in tick_rows),"probe")
    if base.get("prompt_tile",1)==1 and info.get("attention","standard")=="standard":
        times={"v06":times["control"],"v07":times["candidate"],"probe":times["probe"]}
    print(json.dumps(dict(cases=cases,threads=4,us=times,full_response_equal=True,
                          control_width=base.get("prompt_tile",1),
                          attention=info.get("attention","standard"),
                          tick_columns=["request","project","lanes","worker_qk","worker_norm_pv" if info.get("attention") in ("fused","shared") else "worker_pv","worker_softmax"]+
                          (["empty_dispatch","calls","flops"] if dispatch else []),
                          ticks=tick_rows)))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("control",type=Path)
    cli.add_argument("package",type=Path)
    cli.add_argument("--dispatch",action="store_true",help="measure an extra empty worker join before each projection")
    args = cli.parse_args()
    with tempfile.TemporaryDirectory() as d:
        compare(args.control,args.package,Path(d),args.dispatch)
