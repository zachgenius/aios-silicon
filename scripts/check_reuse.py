"""Compare original and candidate prefill kernels on the same Qwen3 weights."""
import argparse
from pathlib import Path
import json
import os
import statistics
import subprocess
import tempfile

from check_source_capture import metadata, request_abi, require

ROOT=Path(__file__).resolve().parents[1]


def review(old,packages,rounds,threads):
    panel=json.loads((ROOT/"results/2026-12-28-e596-602.json").read_text())
    info=metadata(packages[0])
    require(info["source"]["model.safetensors"]==panel["safetensors"] and
            info.get("prompt_tile")==4 and info["capacity"]==128,"expected Qwen3 E646 control")
    abi=request_abi(info)
    stride=abi.size+4*info["vocab"]
    def request(ids,count,eos=0xffffffff):
        return abi.pack(len(ids),count,eos,0,0,*ids,*([0]*(abi.size//4-5-len(ids))))
    def prefix(n,t=1):
        return request([1+(i*331+650)%30000 for i in range(n)],t)
    eos=panel["repeat_four"]["ids"][0][0]
    edge=[prefix(n) for n in (1,2,3,4,5,6,7,8,9,10,11,14,15,16,17,30,31,32,33,127,128)]
    edge.extend([request(panel["inputs"][0],8,eos),prefix(65,64),prefix(3)])
    workload=([prefix(1,8),prefix(2),prefix(3),prefix(4),prefix(7),prefix(8),prefix(16),prefix(32)]+
              [request(row,8) for row in panel["inputs"]])
    def run(exe,frames):
        p=subprocess.run([exe,packages[0]/"data.bin"],input=b"".join(frames),capture_output=True,
                         check=True,timeout=300,env=dict(os.environ,AIOS_THREADS=str(threads)))
        times=list(map(int,p.stderr.splitlines()))
        require(len(times)==len(frames) and len(p.stdout)==stride*len(frames),"response size")
        for i,frame in enumerate(frames):
            limit,stop=abi.unpack(frame)[1:3]
            h=abi.unpack_from(p.stdout,i*stride)
            require(h[4]==0 and h[3]==(limit if stop==0xffffffff else 1),"response status")
            if stop!=0xffffffff:
                require(h[-64]==stop,"EOS")
        return p.stdout,times
    variants=[("v05",old,packages[0])]
    for pkg in packages:
        meta=metadata(pkg)
        require(all(meta[k]==info[k] for k in ("source","capacity","vocab")) and
                meta["files"]["data.bin"]==info["files"]["data.bin"] and meta["parallel_rows"],
                "different model or weight layout")
        variants.append(("tile"+str(meta["prompt_tile"]),ROOT,pkg))
    with tempfile.TemporaryDirectory() as tmp:
        hosts={}
        expected=None
        for label,root,pkg in variants:
            require(label not in hosts,"duplicate tile")
            out=Path(tmp)/label
            subprocess.run([root/"experiments/baremetal/native.sh",pkg,out,"avx2"],check=True)
            exe=hosts[label]=out/"host"
            data,_=run(exe,edge)
            require(data[2*stride:3*stride]==data[-stride:],"request isolation")
            if expected is None:
                expected=data
            require(data==expected,"edge output mismatch "+label)
        times={key:[] for key in hosts}
        gold=None
        for turn in range(rounds):
            order=list(hosts)
            order=order[turn%len(order):]+order[:turn%len(order)]
            for key in order:
                data,t=run(hosts[key],[prefix(4)]+workload)
                if gold is None:
                    gold=data
                    for j,ids in enumerate(panel["repeat_four"]["ids"]):
                        require(list(abi.unpack_from(data,len(data)-(3-j)*stride)[-64:-56])==ids,"E600 tokens")
                require(data==gold,"timed response mismatch "+key)
                times[key].append(t[1:-3]+[sum(t[-3:])])
                print("checked",turn,key,t[1:-3],sum(t[-3:]),flush=True)
    medians={k:list(map(statistics.median,zip(*v))) for k,v in times.items()}
    print(json.dumps(dict(threads=threads,edge_cases=len(edge),exact=True,
                          cases=["1+8","2+1","3+1","4+1","7+1","8+1","16+1","32+1","E600"],
                          samples_us=times,median_us=medians)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("baseline",type=Path,help="trusted v0.5.0 checkout")
    parser.add_argument("packages",nargs="+",type=Path,help="trusted tile-4 package then wider candidates")
    parser.add_argument("--rounds",type=int,choices=range(1,17),default=4)
    parser.add_argument("--threads",type=int,choices=(1,2,4),default=4)
    args=parser.parse_args()
    review(args.baseline,args.packages,args.rounds,args.threads)
