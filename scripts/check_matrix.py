"""Rotate trusted x86 hosts and compare full responses with the E655 control."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import os

from check_source_capture import metadata,request_abi,require


def review(base,hosts,rounds,edges):
    meta=metadata(base)
    require(meta["capacity"]==128 and meta["vocab"]==151936 and meta["prompt_tile"]==8
            and meta["files"]["data.bin"]=="daeac59d9328ba4ac7a81c6249630698f203b0da8ff2c81be57bc4569e504ada",
            "expected Qwen3 E655 package")
    abi=request_abi(meta)
    stride=abi.size+4*meta["vocab"]
    def request(n,limit=1):
        ids=[1+(i*331+650)%30000 for i in range(n)]
        return abi.pack(n,limit,0xffffffff,0,0,*ids,*([0]*(abi.size//4-5-n)))
    def run(host,frames):
        p=subprocess.run([host,base/"data.bin"],input=b"".join(frames),capture_output=True,
                         env=dict(os.environ,AIOS_THREADS="4"),check=True,timeout=240)
        times=list(map(int,p.stderr.splitlines()))
        require(len(times)==len(frames) and len(p.stdout)==len(frames)*stride,"response size")
        for i,frame in enumerate(frames):
            h=abi.unpack_from(p.stdout,i*stride)
            require(h[3:5]==(abi.unpack(frame)[1],0),"response status")
        return p.stdout,times
    labels=[p.parent.name for p in hosts]
    require(len(labels)==len(set(labels)) and len(labels)>=2,"distinct host directories required")
    panel=[(1,8),(3,1),(8,1),(16,1),(24,1),(32,1),(64,1)]
    frames=[request(8)]+[request(*s) for s in panel]
    if edges:
        checks=[request(i) for i in range(1,34)]+[request(i) for i in (47,63,65,95,96,97,127,128)]
        checks+=[request(65,64),request(3)]
        expected=None
        for host in hosts:
            data,_=run(host,checks)
            require(data[2*stride:3*stride]==data[-stride:],"replay")
            if expected is None:
                expected=data
            require(expected==data,"edge response mismatch "+str(host))
    gold=None
    times={k:[] for k in labels}
    for i in range(rounds):
        for j in range(len(hosts)):
            index=(i+j)%len(hosts)
            data,t=run(hosts[index],frames)
            if gold is None:
                gold=data
            label=labels[index]
            require(gold==data,"full response mismatch "+label)
            times[label].append(t[1:])
            print("checked",i,label,t[1:],flush=True)
    medians={k:list(map(statistics.median,zip(*v))) for k,v in times.items()}
    print(json.dumps(dict(cases=panel,edge_count=len(checks) if edges else 0,exact=True,
                          samples_us=times,median_us=medians)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("hosts",type=Path,nargs="+")
    p.add_argument("--rounds",type=int,choices=range(1,17),default=3)
    p.add_argument("--edges",action="store_true")
    args=p.parse_args()
    review(args.base,args.hosts,args.rounds,args.edges)
