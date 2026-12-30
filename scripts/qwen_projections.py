"""E28. Select on the calibration trace alone, then check independent evaluations."""
from math import isfinite
from pathlib import Path
from statistics import median
import sys

from qwen import SHA, check
from qwen_auto import ORDERS, TASKS
from qwen_gate import fields, matched_requests
from qwen_observe import rows

SITES = ("qkv","vocab")
KERNELS = ("generic","fixed","pair")
WIDTHS = ((28,4096),(1,151936))


def gains(triples,p):
    return [100*(1-t[p]/t[0]) for t in triples]


def summarize(label,triples,names):
    print(label,"median ms",*(round(median(t[p] for t in triples),6) for p in range(3)))
    for p in (1,2):
        delta = gains(triples,p)
        print(names[p],"median paired reduction %",round(median(delta),4),
              "wins",sum(d>0 for d in delta),"/",len(delta))


def sweeps(lines):
    check(lines.count("E28 PASS 216 isolated trials")==1,"missing microbenchmark")
    controls = fields(lines,"proj_check")
    check(len(controls)==6,"incomplete CPU controls")
    for i,(site,p,count,size,error) in enumerate(controls):
        j,k = divmod(i,3)
        layers,width = WIDTHS[j]
        check((site,int(p),int(count),int(size))==(SITES[j],k,layers,layers*width)
              and 0<=float(error)<1e-3,"CPU projection mismatch")
    measurements = rows(lines,"proj")
    check(len(measurements)==216,"missing projection trials")
    times = {site:[[None]*3 for _ in range(36)] for site in SITES}
    for i,r in enumerate(measurements):
        n,rem = divmod(i,6)
        group,slot = divmod(rem,3)
        site = SITES[(n+group)%2]
        p = int(ORDERS[n%6][slot])
        ms = float(r["ms_per_sweep"])
        check(r["site"]==site and tuple(int(r[k]) for k in ("round","slot","mode","sweeps"))
              ==(n,slot,p,4) and isfinite(ms) and ms>0,"bad sweep timing or order")
        times[site][n][p] = ms
    return times


def select(micro):
    return tuple(max((1,2),key=lambda p: median(gains(micro[site],p))) for site in SITES)


def validate(lines,calibration):
    check("Clean working tree" in lines and lines[-1:]==["Suite exit=0"],"dirty or incomplete")
    check(sum(s.startswith("E20 compiled 16 Metal kernels (8 direct, 12 indirect pipelines)") for s in lines)==1,
          "wrong archive")
    programs = [s.split(" setup_ms=")[0] for s in lines if s.startswith("E22 indirect_archive_hits=")]
    expected = [(11,"pair","generic")]  # Six isolated programs share one engine.
    if not calibration:
        expected.extend([(10,"generic","generic"),(11,"pair","generic"),(11,"generic","pair")])
    check(programs==[f"E22 indirect_archive_hits={n} trunk=254 whole=259 gate=fixed qkv={q} vocab={v}"
                     for n,q,v in expected],"unmatched projection programs")
    check(sum("strict_archive_hits=8" in s and SHA in s for s in lines)==len(expected),"wrong images")
    utilization = [s.split("=")[1] for s in lines if s.startswith("E28 device_pct=")]
    check(len(utilization)==2 and all(x=="NA" or 0<=int(x)<=100 for x in utilization),"bad utilization")
    micro = sweeps(lines)
    if calibration:
        check(lines.count("E28 calibration complete")==1 and not rows(lines,"proj_request")
              and "E28 PASS 72 matched request trials" not in lines,"expected calibration only")
        print("utilization before/after",utilization)
        return micro,None
    check(lines.count("E28 PASS 72 matched request trials")==1 and "E28 calibration complete" not in lines,
          "expected independent evaluation")
    return micro,matched_requests(lines,"proj",utilization)


def groups(data,key,task=None):
    return [[t[key] for t in triple] for _,times in data for name in TASKS
            if not task or name==task for triple in times[name]]


def report(data):
    for site in SITES:
        summarize(site,[t for micro,_ in data for t in micro[site]],KERNELS)
    if data[0][1] is None:
        return
    for i,label in enumerate(("wall","GPU")):
        for task in TASKS:
            summarize(task+" "+label,groups(data,i,task),("E27",*SITES))
        summarize("all "+label,groups(data,i),("E27",*SITES))


def eligible(run,p):
    def improved(delta):
        return median(delta)>0 and sum(x>0 for x in delta)>len(delta)/2
    return (improved(gains(run[0][SITES[p-1]],2)) and
            all(improved(gains(groups([run],i),p)) for i in range(2)))


def review(paths):
    check(1<=len(paths)<=3,"supply calibration then up to two independent E28 traces")
    starts = set()
    evaluation_source = None
    data = []
    for i,path in enumerate(paths):
        print(path)
        lines = Path(path).read_text().splitlines()
        start = [s for s in lines if s.startswith("Started UTC ")]
        check(len(start)==1 and start[0] not in starts,"missing start or duplicate run")
        starts.add(start[0])
        source = [s for s in lines if s.startswith("Source ")]
        check(len(source)==1,"missing source revision")
        if i==1:
            evaluation_source = source[0]
        elif i>1:
            check(source[0]==evaluation_source,"different evaluation revisions")
        result = validate(lines,i==0)
        report([result])
        if i==0:
            chosen = select(result[0])
            print("calibration choices", *(KERNELS[p] for p in chosen))
            check(len(paths)==1 or chosen==(2,2),"evaluation must match frozen choices")
        else:
            data.append(result)
    if len(data)==2:
        print("Pooled evaluations only")
        report(data)
        candidates = [p for p in (1,2) if all(eligible(run,p) for run in data)]
        winner = max(candidates,key=lambda p:median(gains(groups(data,0),p)),default=0)
        print("Default decision",("E27",*SITES)[winner])


if __name__=="__main__":
    review(sys.argv[1:])
