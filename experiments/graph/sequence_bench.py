"""Paired, warm, fresh-state comparison. No framework imports or audit snapshots."""
from contextlib import contextmanager,ExitStack
from pathlib import Path
from statistics import median
import os
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from hybrid_replay import check
from match35_check import ask,build,cases,EXE,MODEL,digest,report_log
from match35_time import show
from sequence_paths import image,KEYS,LIVE,STEPS,SHORT
from tile_link import image as tile_image


@contextmanager
def serve(keys,expected,feedback=None,short=None):
    with ExitStack() as stack:
        workers={}
        logs={}
        for k in keys:
            if k=="default":
                cmd=[EXE.resolve(),MODEL.resolve(),k]
            elif k=="compact":
                cmd=[tile_image(4,"compact")/"generate"]
            else:
                cmd=[image(k)/"generate"]
            print(k,"executable",digest(cmd[0]))
            logs[k]=image("matrix-scan").parent/(k+".log")
            f=stack.enter_context(logs[k].open("wb"))
            workers[k]=stack.enter_context(subprocess.Popen(cmd,stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,stderr=f,cwd="/"))
        try:
            yield workers
        finally:
            for proc in workers.values():
                proc.stdin.close()
            for key,proc in workers.items():
                check(proc.wait(timeout=60)==0,"worker failed "+key)
                report_log(logs[key],key=="default")
                if key in KEYS+LIVE+STEPS:
                    hit=next(x for x in logs[key].read_text().splitlines() if x.startswith("sequence_hits="))
                    print(key,hit)
                    if key in SHORT:
                        check(short and all(s in logs[key].read_text().splitlines() for s in short),
                              "unexpected short schedule")
                        print(key,short[0])
                    else:
                        check(hit==expected,"unexpected fallback")
                if key in STEPS:
                    info=logs[key].read_text().splitlines()
                    print(key,*[s for s in info if s.startswith("feedback_")])
                    check(f"feedback_steps={feedback}" in info,"wrong feedback count")


def sample(workers,row,shift):
    keys=list(workers)
    check(len(keys)==4,"four-way order")
    result={}
    for j in (0,1,3,2):
        key=keys[(j+shift)%4]
        # Use the exact E368 wire format, including host-side timing.
        label="default" if key=="default" else "compact"
        out,stats=ask({label:workers[key]},label,row)
        check(out==row[2],"timed trajectory "+key+" "+row[0])
        result[key]=stats
    return result


def panel(keys,rows,rounds=8):
    records={s:[] for s in rows}
    if any(key in LIVE+STEPS for key in keys):
        a,b=[(rounds+1)*sum(lo<=n<=hi for n,k in rows) for lo,hi in ((7,32),(33,64))]
        expected=f"sequence_hits={a},{b}"
    else:
        expected="sequence_hits=9,0" if "default" not in keys else "sequence_hits=18,9"
    with serve(keys,expected,(rounds+1)*sum(k-1 for _,k in rows)) as workers:
        for i,group in enumerate(rows.values()):
            sample(workers,group[0],i)
        print("warmups per worker",len(rows))
        for trial in range(rounds):
            shapes=list(rows)
            if (trial//2+trial%2)%2:
                shapes.reverse()
            for s in shapes:
                row=rows[s][trial%2]
                data=sample(workers,row,trial//2+list(rows).index(s)+trial%2)
                show(trial,row,data)
                records[s].append(data)
    for s,values in records.items():
        for key in keys:
            times=[x[key][0] for x in values]
            ratios=[x[keys[0]][0]/x[key][0] for x in values]
            print(s,key,"client ms",median(times),"range",min(times),max(times),
                  "GPU or llama first",median(x[key][2] for x in values),
                  "paired speed vs",keys[0],median(ratios),"wins",sum(r>1 for r in ratios))
    return records


def main():
    check(sys.flags.no_site and sys.flags.isolated,"use isolated Python")
    check(digest(MODEL)=="fa49d3e10c862b249af8daed62cf22e5772b1e4f8ccd0dfeaaf70051563254b8","GGUF drift")
    build()
    rows=cases()
    del rows["held"]
    print("load",os.getloadavg(),"32 + 1 factorial controls")
    trials=panel(KEYS,{(32,1):rows[32,1]})[32,1]
    for a,b in ((0,1),(2,3),(0,2),(1,3)):
        savings=[x[KEYS[a]][0]-x[KEYS[b]][0] for x in trials]
        print("paired ms",KEYS[a],"minus",KEYS[b],median(savings),"range",min(savings),max(savings))
    keys=("compact","panel-scan","matrix-scan","default")
    print("E368 comparison",keys,"load",os.getloadavg())
    records=panel(keys,rows)
    for n,k in ((6,59),(32,33)):
        for key in keys:
            ms=[(x[key][0]-y[key][0])/(k-1) for x,y in
                zip(records[n,k],records[n,1],strict=True)]
            check(min(ms)>0,"feedback estimate")
            print("feedback",n,k,key,"median ms",median(ms),"tok/s",1000/median(ms))
    for n in (32,64):
        for key in keys[1:3]:
            ratio=[x[key][0]/x["default"][0] for x in records[n,1]]
            print(n,key,"paired ms ratio to llama",median(ratio),"range",min(ratio),max(ratio))
    print("load",os.getloadavg())
    print("PASS one submission per native request, every timed greedy ID matched")


if __name__=="__main__":
    main()
