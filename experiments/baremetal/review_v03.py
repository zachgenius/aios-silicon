"""Review E600/601 per-request TSC logs. One warmup pass and four measured passes."""
import argparse
import json
from pathlib import Path
from statistics import median
from compare import require

PROMPTS = [[785,6722,315,15344,374],[3966,1899],[785,7772,11580,304,279,12941,1849,374]]


def review(folder, n):
    vm = json.loads((folder/f"private{n}.json").read_text())
    require(len(vm["rows"])==15 and f"AIOS TEAM {n}\r\n" in vm["intro"] and
            "AIOS VERIFIED CRC32" in vm["intro"], "guest manifest")
    source = (folder/f"linux{n}.log").read_text(errors="replace").splitlines()
    require("BENCH_PASS" in source and "BENCH_FAILED" not in source, "Linux execution")
    hz, rows = {}, {"native":{}, "llama":{}}
    for line in source:
        if line.startswith("CAL "):
            _,mode,cores,ticks,ns=line.split()
            require(mode in rows and mode not in hz and int(cores)==n,"calibration")
            hz[mode]=int(ticks)/int(ns)
        if line.startswith("TRIAL "):
            _,mode,cores,rep,case,ticks,checksum,*ids=line.split()
            k=int(rep)*3+int(case)
            require(mode in rows and int(cores)==n and 0<=int(case)<3 and
                    0<=k<15 and k not in rows[mode] and int(ticks)>0,"trial")
            rows[mode][k]=dict(ids=list(map(int,ids)),checksum=int(checksum),ticks=int(ticks))
    require(hz.keys()==rows.keys() and min(hz.values())>0 and max(hz.values())/min(hz.values())<1.005,
            "TSC disagreement")
    ghz=median(hz.values())
    rows["guest"]=dict(enumerate(vm["rows"]))
    for k in range(15):
        guest=rows["guest"][k]
        require(guest["checksum"]==rows["native"][k]["checksum"],"AIOS final row")
        require(guest["ticks"]>0 and len(guest["ids"])==8 and
                guest["ids"]==rows["guest"][k%3]["ids"]==rows["native"][k]["ids"]==rows["llama"][k]["ids"],
                f"greedy mismatch at {n}/{k}")
    require(vm["eos"]["ids"]==rows["guest"][0]["ids"][:1],"EOS")
    for key in ("checksum","ids"):
        require(vm["replay"][key]==rows["guest"][0][key],"replay")
    result={}
    for mode,trials in rows.items():
        times=[trials[i]["ticks"]/ghz/1e6 for i in range(3,15)]
        medians=[median(times[i::3]) for i in range(3)]
        result[mode]=dict(median_prompt_ms=medians, total_ms=sum(medians),
                          round_ms=[sum(times[i:i+3]) for i in range(0,len(times),3)],
                          output_tps=24000/sum(medians))
    return dict(cores=n,tsc_ghz=ghz,measurements=result,ids=[rows["guest"][i]["ids"] for i in range(3)])


if __name__ == "__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("folder",type=Path)
    cli.add_argument("--cores",type=int,nargs="+",choices=(1,2,4),default=(1,2,4))
    args=cli.parse_args()
    results=[review(args.folder,n) for n in args.cores]
    require(all(r["ids"]==results[0]["ids"] for r in results),"cross-core IDs")
    print(json.dumps(results,indent=2))
