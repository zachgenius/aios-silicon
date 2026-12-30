"""E747. Separate joined wall time, publisher waits and worker task intervals."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

from check_attention import metadata, require, run
from check_scale_cost import TIMER, peak_mode, stage

# Each worker writes its own line before the release publication of done.
# The publisher clears them only between inferences after all tasks joined.
COUNTERS = """
alignas(64) Cycles counts[8][8];
"""
REPORT = r"""
        extern unsigned long long counts[8][8];
        std::memset(counts,0,sizeof(counts));
        auto start_ticks=__builtin_ia32_rdtsc();
        infer(r,arena);
        std::fprintf(stderr,"ticks %llu",__builtin_ia32_rdtsc()-start_ticks);
        for(unsigned i=0;i<4;i++)std::fprintf(stderr," %llu",counts[0][i]);
        for(unsigned i=1;i<4;i++)std::fprintf(stderr," %llu",counts[i][0]);
        std::fputc('\n',stderr);
"""


def measure(pkg,fixture):
    import numpy as np
    info=metadata(pkg)
    with np.load(fixture,allow_pickle=False) as data:
        require(info["source"]==json.loads(data["source"].item()),"source")
        ids=data["ids"].tolist()
    require(len(ids)==info["capacity"],"prefix")
    cases=[(128,1),(len(ids)-63,1),(128,1)]
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        bm,insert=stage(work,pkg)
        shutil.copyfile(pkg/"program.inc",work/"program.inc")
        insert("team.hpp","#pragma once","#pragma once\n"+TIMER.split("struct Sample")[0]+COUNTERS)
        insert("team.hpp","if(run)run(context,id,participants);","""if(run){
            auto begin=sample_clock();
            run(context,id,participants);
            counts[id][0]+=sample_clock()-begin;
        }""")
        insert("team.hpp","publish(epoch,generation);","""auto sent=sample_clock();
    publish(epoch,generation);""")
        insert("team.hpp","if(run)run(ctx,0,participants);","""auto begin=sample_clock();
    if(run)run(ctx,0,participants);
    auto ready=sample_clock();""")
        join="for(unsigned i=1;i<participants;i++)wait_for(done[i],generation);"
        insert("team.hpp",join,join+"""
    auto joined=sample_clock();
    counts[0][0]+=ready-begin;
    counts[0][1]+=joined-ready;
    counts[0][2]+=joined-sent;
    counts[0][3]++;""")
        insert("host.cpp","        infer(r,arena);",REPORT)
        subprocess.run([bm/"native.sh",work,work/"native","avx512f",peak_mode(pkg)],check=True)
        hashes,us=run(pkg,info,cases,4,prefix=ids,replay=0)
        stats=[]
        actual,probe=run(pkg,info,cases,4,prefix=ids,replay=0,exe=work/"native/host",counters=stats)
        require(actual==hashes and len(stats)==3 and all(len(r)==8 and min(r)>0 and
                r[0]>=r[3]>=r[1]+r[2] for r in stats),"counter or output drift")
        print(json.dumps(dict(program=info["program"],sha256=hashes,us=us,probe_us=probe,ticks=stats)))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("pkg",type=Path)
    cli.add_argument("fixture",type=Path)
    measure(**vars(cli.parse_args()))
