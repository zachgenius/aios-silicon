"""Run fixed Qwen3 requests separately to distinguish prefill and feedback."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess

from check_source_capture import metadata,require
from session_vm import Session,command


def measure(pkg,tools,gguf,reverse):
    info=metadata(pkg)
    require(info["capacity"]==128 and info["vocab"]==151936 and info.get("prompt_tile") in (8,16,32),
            "expected Qwen3 wide guest")
    prefix=[1+(i*331+650)%30000 for i in range(32)]
    cases=[([6471],32),(prefix,1),(prefix,32)]
    clocks=[]
    runs={}
    order=["guest","native","peer"]
    for key in (order[::-1] if reverse else order):
        if key=="guest":
            cmd=command(pkg/"vm/disk.img",pkg/"data.bin",4,accel="kvm",cpu="host")
            with Session(cmd) as vm:
                vm.start(4)
                runs[key]=[vm.request(ids,n) for _ in range(5) for ids,n in cases]
                vm.finish()
        else:
            data=gguf if key=="peer" else pkg/"data.bin"
            log=subprocess.check_output([tools/key,data,"4","--split"],text=True,timeout=180)
            rows=runs[key]=[]
            for line in log.splitlines():
                if line.startswith("CAL "):
                    *_,ticks,ns=line.split()
                    clocks.append(int(ticks)/int(ns))
                if line.startswith("TRIAL "):
                    _,name,cores,rep,i,ticks,checksum,*ids=line.split()
                    require(int(cores)==4 and (int(rep),int(i))==divmod(len(rows),3)
                            and name==("llama" if key=="peer" else key),"trial")
                    rows.append(dict(ticks=int(ticks),checksum=int(checksum),ids=list(map(int,ids))))
        require(len(runs[key])==15,"incomplete trial")
    require(len(clocks)==2 and min(clocks)>0 and max(clocks)/min(clocks)<1.005,"TSC calibration")
    baseline=runs["native"][:3]
    require(baseline[1]["ids"]==baseline[2]["ids"][:1],"first output changed")
    summary={}
    for key,rows in runs.items():
        for j,row in enumerate(rows):
            expected=baseline[j%3]
            require(row["ticks"]>0 and len(row["ids"])==cases[j%3][1] and row["ids"]==expected["ids"],
                    f"greedy mismatch {key} trial {j}")
            require(key=="peer" or row["checksum"]==expected["checksum"],"AIOS final score checksum")
        samples=[[r["ticks"]/median(clocks)/1e6 for r in rows[i::3]] for i in range(3,6)]
        t=list(map(median,samples))
        summary[key]=dict(samples_ms=samples,median_ms=t,incremental_ms=(t[2]-t[1])/31)
    print(json.dumps(dict(reverse=reverse,tsc_ghz=clocks,cases=["1+32","32+1","32+32"],
         ids=[r["ids"] for r in baseline],measurements=summary)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("package",type=Path)
    p.add_argument("tools",type=Path)
    p.add_argument("gguf",type=Path)
    p.add_argument("--reverse",action="store_true")
    args=p.parse_args()
    measure(args.package,args.tools,args.gguf,args.reverse)
