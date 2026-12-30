"""Validate clean E27 records before comparing each variant with generic BF16."""
from math import isfinite
from pathlib import Path
from statistics import median
import sys

from qwen import check, SHA
from qwen_auto import TASKS, ORDERS, records
from qwen_observe import inspect, reference, rows

NAMES = ("generic", "fixed", "fused")


def fields(lines, tag):
    return [s.split(",")[1:] for s in lines if s.startswith(tag+",")]


def validate(lines):
    check(any(s.startswith(("E20 compiled 15 Metal kernels (8 direct, 11 indirect pipelines)",
                            "E20 compiled 16 Metal kernels (8 direct, 12 indirect pipelines)")) for s in lines),
          "wrong shader archive")
    check(lines.count("E27 PASS 108 isolated and 72 matched request trials")==1, "missing completion")
    check(sum("strict_archive_hits=8" in s and SHA in s for s in lines)==3, "wrong images")
    for name, hits, prefix, full in zip(NAMES, (9,10,10), (254,254,226), (259,259,231)):
        tag = f"E22 indirect_archive_hits={hits} trunk={prefix} whole={full} gate={name} "
        check(sum(s.startswith(tag) for s in lines)==1, "wrong replay program")
    samples = [s.split("=")[1] for s in lines if s.startswith("E27 device_pct=")]
    check(len(samples)==2 and all(x=="NA" or 0<=int(x)<=100 for x in samples), "bad utilization")
    controls = fields(lines,"gate_check")
    check(len(controls)==3, "missing gate reference")
    for p,(mode,commands,size,error) in enumerate(controls):
        check((int(mode),int(commands),int(size))==(p,28 if p==2 else 56,28*3072)
              and 0<=float(error)<1e-3, "gate mismatch")

    micro = rows(lines,"gate")
    check(len(micro)==108, "incomplete series")
    isolated = [[None]*3 for _ in range(36)]
    for i,r in enumerate(micro):
        n, slot = divmod(i,3)
        p = int(ORDERS[n%6][slot])
        ms = float(r["ms_per_sweep"])
        check(tuple(int(r[k]) for k in ("round","slot","mode","sweeps"))==(n,slot,p,4)
              and isfinite(ms) and ms>0, "isolated schedule or time")
        isolated[n][p] = ms
    return isolated, matched_requests(lines,"gate",samples)


def matched_requests(lines,tag,samples):
    """Validate the common E27/E28 CPU controls and balanced autonomous trials."""
    check(sum(s.startswith("E22 PASS both immediate EOS") for s in lines)==3, "missing limits")
    ids = reference()
    parity, numeric = records(lines,"parity"), records(lines,"numeric")
    check(set(parity)==set(numeric)==set(TASKS), "missing oracle")
    captures = fields(lines,tag+"_logits")
    check(captures==[[task,str(p),str(len(ids[task])*151936)]
                     for task in TASKS for p in (1,2)], "candidate capture drift")
    for task,(prompt,cap,count) in TASKS.items():
        a, b = parity[task], numeric[task]
        n = prompt+count-1
        check([int(x) for x in a["ids"].rstrip(",").split(",")]==ids[task] and
              tuple(int(a[k]) for k in ("prompt","generated","positions","layers","logits"))==
              (prompt,count,n,28*n,151936*n) and a["stop"]==("eos" if count<cap else "length")
              and int(b["selected"])==count and int(b["logits"])==151936*count and
              float(b["direct_rel"])==0 and all(0<=float(x)<1e-3 for x in
              (a["max_layer"],a["max_logits"],b["cpu_rel"])), "CPU or direct drift")

    requests = rows(lines,tag+"_request")
    check(len(requests)==72,"incomplete requests")
    times = {t:[[None]*3 for _ in range(6)] for t in TASKS}
    for i,r in enumerate(requests):
        n, remainder = divmod(i,12)
        index, slot = divmod(remainder,3)
        j = (index+n)%4
        task = list(TASKS)[j]
        prompt, cap, count = TASKS[task]
        p = int(ORDERS[(n+j)%6][slot])
        wall, gpu = float(r["wall_ms"]),float(r["gpu_ms"])
        check(r["task"]==task and r["stop"]==("eos" if count<cap else "length")
              and tuple(int(r[k]) for k in ("round","index","slot","mode","steps","ids","commits","waits"))
              ==(n,index,slot,p,prompt+count-1,count,1,1) and int(r["thermal"]) in range(3)
              and isfinite(wall) and 0<gpu<=wall, "request schedule, work or time")
        times[task][n][p] = wall,gpu
    print("utilization before/after",samples,"thermal",sorted(set(r["thermal"] for r in requests)))
    return times


def compare(label,triples):
    print(label, "median ms", *(round(median(t[p] for t in triples),4) for p in range(3)))
    for p in (1,2):
        gain = [100*(1-t[p]/t[0]) for t in triples]
        print(NAMES[p],"median paired reduction %",round(median(gain),3),
              "wins",sum(v>0 for v in gain),"/",len(gain))


def report(data):
    sweeps = [row for micro,_ in data for row in micro]
    compare("isolated", sweeps)
    print("isolated median logical BF16 GB/s", *(round(median(
        28*6144*1024*2/(r[p]*1e6) for r in sweeps),2) for p in range(3)))
    for column,label in enumerate(("wall","GPU")):
        all_tasks = []
        for task in TASKS:
            triples = [[t[column] for t in row] for _,times in data for row in times[task]]
            compare(task+" "+label,triples)
            all_tasks.extend(triples)
        compare("all "+label,all_tasks)


if __name__=="__main__":
    check(len(sys.argv)>1,"supply GATE=1 trace paths")
    data = []
    starts = set()
    for path in sys.argv[1:]:
        print(path)
        lines = inspect(Path(path))
        start = [s for s in lines if s.startswith("Started UTC ")]
        check(len(start)==1 and start[0] not in starts, "duplicate run or missing start")
        starts.add(start[0])
        data.append(validate(lines))
        report(data[-1:])
    if len(data)>1:
        print("Pooled")
        report(data)
