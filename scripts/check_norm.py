"""Linux-only probes for the compiled shared-attention schedule."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from check_attention import metadata, panel, require, run
from check_scale_cost import peak_mode, stage

# One cache-line-aligned row per worker. Each dispatch joins before the host
# reads the counters. TLS is only present in the temporary Linux build.
COLUMNS = ["empty_join","qk_dispatch","value_dispatch","qk","norm_pv",
           "scale_max","exp_sum","divide","scale","exp","load_clock","rows","groups"]
TIMER = r"""
using Stamp = unsigned long long;
alignas(64) Stamp stats[8][16];
static thread_local unsigned lane_id;
static inline Stamp stamp(){
    _mm_lfence();
    Stamp t=__rdtsc();
    _mm_lfence();
    return t;
}
struct Interval{
    unsigned col;
    Stamp start;
    explicit Interval(unsigned c):col(c),start(stamp()){}
    ~Interval(){ stats[lane_id][col]+=stamp()-start; }
};
"""
REPORT = r"""
        extern unsigned long long stats[8][16];
        std::memset(stats,0,sizeof(stats));
        infer(r,arena);
        std::fprintf(stderr,"ticks");
        for(unsigned c=0;c<13;c++){
            unsigned long long total=0;
            for(auto& s:stats)total+=s[c];
            std::fprintf(stderr," %llu",total);
        }
        std::fputc('\n',stderr);
"""


def probe(pkg,work,split):
    bm,insert = stage(work,pkg)
    insert("host.cpp","        infer(r,arena);",REPORT)
    insert("team.hpp","#pragma once","#pragma once\n"+TIMER)
    insert("team.hpp","    unsigned prior=0;","    lane_id=id;\n    unsigned prior=0;")
    lines = (pkg/"program.inc").read_text().splitlines()
    hits = [0,0]
    for i,line in enumerate(lines):
        if "attention_heads<" not in line:
            continue
        k = int("shared_values<" in line)
        require(k or "shared_scores<" in line,"unknown dispatch")
        hits[k]+=1
        line = line.replace("(uint h){",f"(uint h){{Interval worker({3+k});")
        lines[i] = ('    {Interval empty(0);team::dispatch([](const void*,unsigned,unsigned)'
                    '{asm volatile("":::"memory");},nullptr);}\n'
                    f'    {{Interval pub({1+k});'+line+'}')
    require(hits[0]==hits[1]>0,"shared pairs")
    (work/"program.inc").write_text("\n".join(lines)+"\n")
    # A full 32-position tile divides evenly into the groups in the two
    # measured packages. Exclude single-position decode from row probes.
    insert("shared_attention.hpp","            __m512 acc[Group][vectors]={};",
           "            stats[lane_id][12]++;\n            __m512 acc[Group][vectors]={};")
    def patch(before,after):
        insert("attention.hpp",before,after)
    peak = '    float peak=-__builtin_inff(),sum=0;'
    patch(peak,peak+"""
    auto* row=stats[lane_id];
    if constexpr(NormalizeOnly){row[11]++; Interval overhead(10);}
    Stamp start=stamp(),mid;""")
    patch('    uint j=0;', '''    mid=stamp();
    if constexpr(NormalizeOnly)row[5]+=mid-start;
    start=mid;
    uint j=0;''')
    sentinel = '    if(peak==-__FLT_MAX__)for(uint t=live;t<Capacity;t++)sum+=1.f;'
    patch(sentinel,sentinel+"""
    mid=stamp();
    if constexpr(NormalizeOnly)row[6]+=mid-start;
    start=mid;""")
    patch("        if constexpr(NormalizeOnly)return;",
          "        if constexpr(NormalizeOnly){row[7]+=stamp()-start;return;}")
    if split:
        patch("""        peak=peak>x?peak:x;""","""    }
    if constexpr(NormalizeOnly)row[8]+=stamp()-start;
    for(uint t=0;t<live;t++){
        float x=scores[t];
        peak=peak>x?peak:x;""")
        patch("            for(uint i=0;i<8;i++)sum+=scores[j+i];","")
        patch("        sum+=scores[t];\n    }","""    }
    if constexpr(NormalizeOnly)row[9]+=stamp()-start;
    for(uint t=0;t<live;t++)sum+=scores[t];""")
    (work/"data.bin").symlink_to((pkg/"data.bin").resolve())
    subprocess.run([bm/"native.sh",work,work/"native","avx512f"],check=True)


def measure(pkg,rounds):
    info = metadata(pkg)
    require(peak_mode(pkg)=="scalar","phase decomposition requires the scalar peak control")
    require(info.get("attention")=="shared" and info.get("projection")=="register"
            and info["capacity"]==2048 and info["prompt_tile"]==32,"expected shared panel")
    cases = panel(2048)
    with tempfile.TemporaryDirectory() as root:
        paths = [pkg,Path(root)/"combined",Path(root)/"split"]
        for i,p in enumerate(paths[1:]):
            p.mkdir()
            probe(pkg,p,bool(i))
        expected = None
        rows = []
        for r in range(rounds):
            for j in ([0,1,2] if r%2==0 else [2,1,0]):
                ticks = []
                hashes,us = run(paths[j],info,cases,4,counters=ticks)
                if expected is None:
                    expected = hashes
                require(hashes==expected and len(ticks)==(len(cases) if j else 0),"response, replay or counters")
                for t in ticks:
                    require(len(t)==len(COLUMNS) and min(t)>=0,"bad counters")
                if j:
                    t = ticks[-2]
                    require(min(t[:8]+t[10:])>0 and t[11] in (2*t[12],4*t[12])
                            and all((x>0)==(j==2) for x in t[8:10]),"incomplete probe")
                rows.append(dict(build=j,us=us,ticks=ticks))
                print("checked",j,us[-2],ticks[-2] if j else [],flush=True)
        print(json.dumps(dict(cases=cases,threads=4,columns=COLUMNS,program=info["program"],
                              weights=info["files"]["data.bin"],sha256=expected,runs=rows)))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("package",type=Path)
    cli.add_argument("--rounds",type=int,default=2,choices=(1,2))
    args = cli.parse_args()
    measure(args.package,args.rounds)
