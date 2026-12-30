"""Count the v0.9 tile's weight visits. Time isolated stream controls on Linux."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from statistics import median
import subprocess
import tempfile

from check_scale import metadata, require

# No inference in this probe. Preserve the actual group and panel visit order.
# Each mode consumes the same 16 BF16 words. A register barrier keeps loads
# and conversions live without writing another copy to memory.
PROBE = r"""
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <cstdint>
#include <immintrin.h>
#include "team.hpp"
extern "C" [[noreturn]] void team_timeout(){std::abort();}
struct Job {unsigned n,k,rows; size_t offset;};
static constexpr Job jobs[]={
#include "jobs.inc"
};
static unsigned short* data;
template<bool convert>
static void run(const void* ctx,unsigned id,unsigned count){
    auto [n,k,rows,offset]=*static_cast<const Job*>(ctx);
    unsigned groups=(n+rows-1)/rows;
    for(unsigned g=groups*id/count;g<groups*(id+1)/count;g++){
        if(g%4)continue;
        unsigned top=(g+4)*rows<n?(g+4)*rows:n;
        for(unsigned t=0;t<32;t+=rows==3?8:(t>=24?4:6)){
            unsigned step=rows==3?8:(t>=24?4:6);
            unsigned row=g*rows;
            auto visit=[&](unsigned r){
                auto w=data+offset+size_t(r)*k;
                for(unsigned j=0;j<k;j+=16){
                    auto u=_mm256_loadu_si256((const __m256i*)(w+j));
                    if constexpr(convert){
                        auto v=_mm512_slli_epi32(_mm512_cvtepu16_epi32(u),16);
                        asm volatile(""::"v"(v));
                    }else asm volatile(""::"x"(u));
                }
            };
            for(;row+rows<=top;row+=rows)for(unsigned r=0;r<rows;r++)visit(row+r);
            for(;row<top;row++)for(unsigned l=0;l<step;l++)visit(row);
        }
    }
}
int main(int argc,char** argv){
    if(argc!=2)return 1;
    auto f=std::fopen(argv[1],"rb");
    if(!f)return 2;
    std::fseek(f,0,SEEK_END);
    long n=std::ftell(f);
    std::rewind(f);
    data=(unsigned short*)std::malloc(n);
    if(!data || std::fread(data,1,n,f)!=size_t(n))return 3;
    std::fclose(f);
    for(auto j:jobs)if(j.offset+size_t(j.n)*j.k>size_t(n)/2)return 4;
    team::team_init(4);
    std::thread workers[3];
    for(unsigned i=1;i<4;i++){
        workers[i-1]=std::thread(team::team_worker,i);
        team::team_ready(i);
    }
    for(int trial=-1;trial<6;trial++)for(int i=0;i<2;i++){
        bool convert=(trial&1)^i;
        auto start=std::chrono::steady_clock::now();
        for(auto& job:jobs)team::dispatch(convert?run<true>:run<false>,&job);
        auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now()-start).count();
        if(trial>=0)std::printf("%u %lld\n",unsigned(convert),(long long)ns);
    }
    team::team_finish();
    for(auto& t:workers)t.join();
    std::free(data);
}
"""


def measure(pkg,survey=False):
    meta = metadata(pkg)
    require(meta.get("attention")=="fused" and meta["prompt_tile"]==32,"expected v0.9 fused tile")
    source = (pkg/"program.inc").read_text()
    pattern = r"project<(\d+),(\d+),false(,4)?>\(active,m\+\d+\+0\*promptStride,m\+(\d+),"
    jobs = [(int(n),int(k),4 if quad else 3,int(offset)) for n,k,quad,offset in re.findall(pattern,source)]
    require(len(jobs)==source.count("project<") and jobs,"unsupported projection list")
    size = (pkg/"data.bin").stat().st_size
    for n,k,rows,off in jobs:
        require(n>=rows and k>0 and k%16==off%2==0 and off+2*n*k<=size,"unsafe probe extent")
    shapes = Counter((n,k,r) for n,k,r,_ in jobs)
    unique = sum(n*k for n,k,_,_ in jobs)
    words = sum(((n-n%r)*(4 if r==3 else 6)+n%r*32)*k for n,k,r,_ in jobs)
    require("avx512f" in Path("/proc/cpuinfo").read_text().split(),"requires AVX-512F")
    if survey:
        return sweep(pkg,info=meta,jobs=jobs,shapes=sorted(shapes),source=source)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root/"jobs.inc").write_text("".join(f"{{{n},{k},{r},{off//2}}},\n" for n,k,r,off in jobs))
        exe = root/"probe"
        subprocess.run(["g++","-std=c++20","-O3","-pthread","-mavx512f","-I",root,"-I",
                        Path(__file__).resolve().parents[1]/"experiments/baremetal",
                        "-x","c++","-","-o",exe],input=PROBE,text=True,check=True)
        output = subprocess.check_output([exe,pkg/"data.bin"],timeout=180,text=True)
    samples = {"load":[],"widen":[]}
    for line in output.splitlines():
        mode,ns = map(int,line.split())
        samples[("load","widen")[mode]].append(ns)
    require(all(len(v)==6 and min(v)>0 for v in samples.values()),"incomplete probe")
    print(json.dumps(dict(program=meta["program"],weights=meta["files"]["data.bin"],
                          shapes=[[*k,v] for k,v in sorted(shapes.items())],matrix_words=unique,
                          visited_words=words,samples_ns=samples,
                          median_ns={k:median(v) for k,v in samples.items()})))


def sweep(pkg,info,jobs,shapes,source):
    bm = Path(__file__).resolve().parents[1]/"experiments/baremetal"
    stride = int(re.search(r"constexpr size_t promptStride=(\d+);",source)[1])
    require(0<stride<=1<<20 and 0<len(shapes)<=32,"survey bounds")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        tile = (bm/"tile.hpp").read_text()
        (root/"survey_tile.hpp").write_text(
            f"constexpr size_t promptStride={stride},numShapes={len(shapes)};\n"+tile)
        (root/"survey_jobs.inc").write_text("".join(
            f"make<{n},{k},{r}>({shapes.index((n,k,r))},{o}),\n" for n,k,r,o in jobs))
        exe=root/"survey"
        subprocess.run(["g++","-std=c++20","-O3","-pthread","-mavx2","-mf16c","-mfma",
                        "-fno-strict-aliasing","-ffp-contract=off","-DAIOS_AVX2","-DAIOS_ZMM",
                        "-I",root,"-I",bm,bm/"matrix_survey.cpp","-o",exe],check=True)
        out=subprocess.check_output([exe,pkg/"data.bin"],text=True,timeout=300)
    samples=[[] for _ in range(10)]
    for line in out.splitlines():
        index,*ns=map(int,line.split())
        require(len(ns)==len(shapes) and min(ns)>0,"survey timings")
        samples[index].append(ns)
    require(all(len(s)==5 for s in samples),"incomplete survey")
    print(json.dumps(dict(program=info["program"],shapes=shapes,
                          groups=[[r,p] for r in (3,4) for p in (1,2,4,8,16)],
                          samples_ns=samples,exact=True)))


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("package",type=Path)
    cli.add_argument("--survey",action="store_true")
    args=cli.parse_args()
    measure(args.package,args.survey)
