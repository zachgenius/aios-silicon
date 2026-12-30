"""Short screening rounds. Always include the pinned E122 program."""
from contextlib import ExitStack
from statistics import median
from pathlib import Path
import hashlib
import os
import sys
import subprocess

from perf_window import idle_required
from test_window import prompt,record,check

ROOT=Path("build/capture/e122")

def screen(image,variants):
    idle_required()
    data=record(prompt(4096),12)
    expected=[21718,13,576,6722,315,9625,374,12095,13,576,6722,315]
    print("input",hashlib.sha256(data).hexdigest())
    with ExitStack() as stack:
        jobs={}
        rows={}
        for name in ["original",*variants]:
            binary=(ROOT if name=="original" else image)/"window"
            print(name,binary,hashlib.sha256(binary.read_bytes()).hexdigest())
            jobs[name]=stack.enter_context(subprocess.Popen([binary,"generate"],
                           env=dict(os.environ,AIOS_TILE=name),stdin=subprocess.PIPE,stdout=subprocess.PIPE))
            rows[name]=[]
        for rep in range(-1,4):
            idle_required()
            order=list(jobs)
            order=order[rep:]+order[:rep]
            for k in order:
                p=jobs[k]
                p.stdin.write(data)
                p.stdin.flush()
                fields=p.stdout.readline().split()
                check(list(map(int,fields[:2]))==[4096,12] and int(fields[2])==17 and
                      list(map(int,fields[7:]))==expected,"screening result")
                a,b,c,d=map(float,fields[3:7])
                times=[a,b-a,b,c,d-c]
                print("sample",rep,k,"submits",int(fields[2]),*times)
                if rep>=0:
                    rows[k].append(times)
        for p in jobs.values():
            p.stdin.close()
            check(p.wait(timeout=30)==0,"engine")
    for k,v in rows.items():
        print(k,"median first/decode/request/first_gpu/decode_gpu ms",list(map(median,zip(*v))))
    idle_required()
    print("PASS warmup and 4 repeats per engine, matched all 12 IDs")

if __name__=="__main__":
    screen(Path(sys.argv[1]),sys.argv[2:])
