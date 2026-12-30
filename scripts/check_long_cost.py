"""E736. Separate joined prompt dispatches from nested softmax work."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from check_attention import metadata, require, run
from check_context import cases, linux, pack, verify
from check_feedback import digest
from check_scale_cost import stage, peak_mode, TIMER, REPORT

COLUMNS=["total","scores","values_including_norm","projection","lanes","norm_worker_sum"]


def profile(pkg):
    info=metadata(pkg)
    cap=info["capacity"]
    require(info["attention"]=="shared" and info["prompt_tile"]==32
            and peak_mode(pkg)=="avx512-prefill","expected shared AVX512 prefill")
    prefix=cases(cap)[1][0]
    trial=[(128,1),(len(prefix),1),(128,1)]
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        bm,insert=stage(work,pkg)
        insert("team.hpp","#pragma once","#pragma once\n"+TIMER)
        insert("host.cpp","        infer(r,arena);",REPORT)
        insert("row_norm.hpp","const uint* live,float scale){","const uint* live,float scale){Sample norm(4);")
        insert("team.hpp","unsigned* err,LaneFn fn){","unsigned* err,LaneFn fn){Sample lane(3);")
        lines=(pkg/"program.inc").read_text().splitlines()
        count=[0]*3
        for i,line in enumerate(lines):
            for k,marker in enumerate(("shared_scores<","shared_values<","panel_project<")):
                if marker in line and line.lstrip().startswith(("attention_heads<","panel_project<")):
                    lines[i]="    {Sample timed("+str(k)+");"+line+"}"
                    count[k]+=1
        require(min(count)>0 and count[0]==count[1],"timed operations")
        (work/"program.inc").write_text("\n".join(lines)+"\n")
        subprocess.run([bm/"native.sh",work,work/"native","avx512f",peak_mode(pkg)],check=True)
        base,us=run(pkg,info,trial,4,prefix=prefix,replay=0)
        counters=[]
        actual,instrumented=run(pkg,info,trial,4,prefix=prefix,replay=0,
                                exe=work/"native/host",counters=counters)
        require(base==actual and len(counters)==3 and min(counters[1])>0,"profile drift")
        print(json.dumps(dict(capacity=cap,program=info["program"],sha256=base,us=us,
                              instrumented_us=instrumented,columns=COLUMNS,ticks=counters,sites=count)))


def sweep(pkg,ref,options):
    """Change only the loop spans of an existing depth-128 Linux program."""
    info=metadata(pkg)
    old=json.loads(ref.read_text())
    require(old["capacity"]==info["capacity"] and old["program"]==info["program"]
            and info.get("feedback_heads") and peak_mode(pkg)=="avx512-prefill","profile mismatch")
    prefix=cases(info["capacity"])[1][0]
    trial=[(128,1),(len(prefix),1),(128,1)]
    samples=[]
    for option in options:
        k,v=map(int,option.split(","))
        require(k in (0,64,128,256) and v in (0,32,64,128,256,512),"span size")
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp)
            bm,_=stage(work,pkg)
            text=(pkg/"program.inc").read_text()
            for method,group,span in (("scores",4,k),("values",2,v)):
                key=f"shared_{method}<128,{info['capacity']},promptStride/4,{group}>"
                require(text.count(key)==old["sites"][0],"compile shape")
                if span:
                    text=text.replace(key,key[:-1]+f",{span}>")
            (work/"program.inc").write_text(text)
            subprocess.run([bm/"native.sh",work,work/"native","avx512f",peak_mode(pkg)],check=True)
            actual,us=run(pkg,info,trial,4,prefix=prefix,replay=0,exe=work/"native/host")
            require(actual==old["sha256"],"changed output")
            print("checked",k,v,us,flush=True)
            samples.append(dict(keys=k,values=v,us=us,program=digest(work/"program.inc"),
                                engine=digest(work/"native/engine.o")))
    print(json.dumps(dict(sha256=old["sha256"],samples=samples)))


def peer(tool,gguf,ref,size,capacity=None):
    import os
    old=json.loads(ref.read_text())
    verify(old)
    cap=old["capacity"]
    capacity=cap if capacity is None else capacity
    require(cap<=capacity,"peer context too small")
    require(32<=size<=cap and size%32==0 and digest(gguf)==old["files"]["gguf"],"microbatch or weights")
    with tempfile.TemporaryFile() as f:
        f.write(pack(old["runs"]["native"]["ids"]))
        f.seek(0)
        os.environ["AIOS_UBATCH"]=str(size)
        os.environ["AIOS_CONTEXT_POSITIONS"]=str(cap)
        os.environ["AIOS_CONTEXT_CAPACITY"]=str(capacity)
        rows,_,ghz=linux(tool,gguf,mode="--context",cases=cases(cap),stdin=f)
    from check_context import summarize
    run=summarize(rows)
    print(json.dumps(dict(capacity=capacity,positions=cap,ubatch=size,ghz=ghz,history=old["history"],run=run,
                          gguf=old["files"]["gguf"],peer=digest(tool))))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    modes=parser.add_subparsers(dest="action",required=True)
    modes.add_parser("profile").add_argument("pkg",type=Path)
    probe=modes.add_parser("sweep")
    probe.add_argument("pkg",type=Path)
    probe.add_argument("ref",type=Path)
    probe.add_argument("options",nargs="+")
    bench=modes.add_parser("peer")
    for field in ("tool","gguf","ref"):
        bench.add_argument(field,type=Path)
    bench.add_argument("size",type=int)
    bench.add_argument("--capacity",type=int,choices=(2048,4096,8192))
    a=parser.parse_args()
    if a.action=="profile":
        profile(a.pkg)
    elif a.action=="sweep":
        sweep(a.pkg,a.ref,a.options)
    else:
        peer(a.tool,a.gguf,a.ref,a.size,a.capacity)
