"""E391 matched resident timing. One command buffer and one wait per request."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from phase_check import check,digest,image,logs,verify_images
from match35_check import EXE,MODEL,cases,ask,report_log
from step_time import verify
from phase_stats import KEYS,order,report


def collect(rows,*,paired=False):
    copies=2 if paired else 1
    probe="timeline" if paired else "sample"
    configs={"chain":("chain","base"),"old":("chain",probe),
             "base":("narrow","base"),"split":("narrow","split"),
             "sample":("narrow",probe)}
    trials=[]
    check((1+6*len(rows))*copies<=64,"panel budget")
    previous=None
    with TemporaryDirectory() as tmp,ExitStack() as stack:
        workers={}
        files={}
        for tag in KEYS:
            env=os.environ.copy()
            if tag=="llama":
                cmd=[EXE.resolve(),MODEL.resolve(),"default"]
            else:
                key,mode=configs[tag]
                cmd=[image(key)/("generate" if mode=="base" else "phase")]
                env["AIOS_PHASE"]=mode
            print("worker",tag,digest(cmd[0]))
            files[tag]=Path(tmp)/tag
            log=stack.enter_context(files[tag].open("wb"))
            workers[tag]=stack.enter_context(subprocess.Popen(cmd,cwd="/",env=env,stderr=log,
                                               stdin=subprocess.PIPE,stdout=subprocess.PIPE))
        try:
            for r in range(-1,6):
                idx=[0] if r<0 else list(range(len(rows)))
                if r%2:idx.reverse()
                for j in idx:
                    row=rows[j]
                    name,ids,gold=row
                    records=[{} for _ in range(copies)]
                    for tag in order(r+j):
                        if paired:check(tag!=previous,"expected worker switch")
                        previous=tag
                        label="default" if tag=="llama" else "compact"
                        for values in records:
                            out,times=ask({label:workers[tag]},label,row)
                            check(out==gold,"greedy mismatch "+name+" "+tag)
                            values[tag]=times[:3]  # client, worker, GPU or llama first output
                    for values in records:
                        trials.append([r,name,len(ids),len(gold),values])
                print("finished round",r,"requests per worker",len(trials),"load",os.getloadavg())
        finally:
            for p in workers.values():p.stdin.close()
            for tag,p in workers.items():
                if p.wait(timeout=60):
                    print("failed",tag,files[tag].read_text()[-700:])
        for tag,p in workers.items():
            check(p.returncode==0,"worker "+tag)
            if tag=="llama":
                report_log(files[tag],True)
                continue
            lines=files[tag].read_text().splitlines()
            key,mode=configs[tag]
            expected=[(n,k,k,v[tag][2]) for _,_,n,k,v in trials]
            phases=logs(lines,key,mode,expected)
            print(tag,"verified",len(trials),"requests",sum(k-1 for _,_,_,k,_ in trials),"steps")
            if mode==probe:
                for row,phase in zip(trials,phases,strict=True):
                    row[-1][tag].extend(phase)  # prompt, gap, feedback, GPU outside passes
    return trials


def main(held=False):
    verify_images()
    verify()
    panel=cases()
    rows=panel["held"] if held else panel[6,59]+panel[32,33]
    trials=collect(rows)
    for row in trials:
        print("timing",json.dumps(row,separators=(",",":"),allow_nan=False))
    report(trials,held)
    print("PASS exact greedy IDs including warmups, routing and single submissions")


if __name__=="__main__":
    main()
