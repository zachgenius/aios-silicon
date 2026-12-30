"""E393. One resident worker, paired prompt order, no stage timestamps."""
from itertools import permutations
from pathlib import Path
from time import perf_counter_ns,sleep
import json
import os
import re
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from held_check import ENGINES,panel_data,request,worker


def snapshot():
    def read(*args):
        return subprocess.check_output(args,text=True,errors="replace",timeout=5)
    info=read("/usr/sbin/ioreg","-r","-d","1","-c","IOAccelerator")
    util=re.search(r'"Device Utilization %"\s*=\s*(\d+)',info)
    pressure=read("/usr/sbin/sysctl","-n","kern.memorystatus_vm_pressure_level")
    vm=read("/usr/bin/vm_stat")
    def counter(label):
        return int(re.search(r"^"+label+r":\s*(\d+)",vm,re.M)[1])
    return dict(gpu=int(util[1]) if util else None,pressure=int(pressure),
                free_pages=counter("Pages free"),swapouts=counter("Swapouts"),
                load=os.getloadavg()[0])


def stream(issue,panel,r):
    order=[(r+i)%8 for i in range(8)]
    if r%2:order.reverse()
    order+=order[4:]+order[:4]
    # No diagnostic work or deliberate pauses between these requests.
    start=perf_counter_ns()
    times=[request(issue,panel,i) for i in order]
    wall=(perf_counter_ns()-start)/1e6
    return dict(order=order,times=times,wall=wall)


def pause(issue,panel,r,delays=(5,30)):
    windows=[]
    for delay in (delays if r%2==0 else delays[::-1]):
        setup=issue(0,1,32,1)
        start=perf_counter_ns()
        sleep(delay-.5)
        state=snapshot()
        sleep(max(0.,delay-(perf_counter_ns()-start)/1e9))
        elapsed=(perf_counter_ns()-start)/1e6
        timing=request(issue,panel,r)
        windows.append(dict(delay=delay,setup=setup,elapsed=elapsed,state=state,times=timing))
    return dict(prompt=r,windows=windows)


def main(run):
    panel=panel_data()
    for args in (("batt",),("therm",)):
        print(subprocess.check_output(["/usr/bin/pmset","-g",*args],text=True).strip())
    # Each of the first six permutations occurs once. The extra two
    # launches reverse each other, keeping all pairwise orders balanced.
    perms=list(permutations(ENGINES))
    orders=[perms[i] for i in (0,5,3,1,4,2)]
    if run==pause:
        orders.extend((perms[4],perms[2]))
    for r,order in enumerate(orders):
        for engine in order:
            print("starting",run.__name__,r,engine)
            before=snapshot()
            with worker(panel,engine) as issue:
                row=run(issue,panel,r)
                after=snapshot()
            row.update(test=run.__name__,round=r,engine=engine,before=before,after=after)
            print("measurement",json.dumps(row,separators=(",",":"),allow_nan=False))
    print("PASS",run.__name__,"held panel, exact IDs and request counts")
