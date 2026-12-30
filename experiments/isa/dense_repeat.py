"""E272. Rebuild control and selected schedules, change the 4K prompt and separate fresh process time."""
from pathlib import Path
import subprocess
import tempfile
import time
import random

from operands import (audit, build, folder, link, program, compile_host, EXTRA, snapshot,
                      require, digest, prompt, record, invoke, bench, worker, np)
from tiles import unpack


def rebuilt(base):
    root=Path(tempfile.mkdtemp(dir="build/isa",prefix="recheck-")).resolve()
    link(root,base)
    (root/"groups.json").hardlink_to(base/"groups.json")
    (root/"straight.inc").write_text(program(root))
    compile_host(root,EXTRA)
    return root


def fresh(names):
    # New processes, warm filesystem. Include spawning, verified loading and teardown.
    # The difference between process and request time cannot isolate repacking by itself.
    ids=prompt(256)
    data=record(ids,4)
    print("launch fixture",len(ids),digest(data))
    seq=None
    order=list(names)
    rng=random.Random(272)
    results={k:[] for k in order}
    for r in range(-1,6):
        if r%2==0:rng.shuffle(order)
        else:order.reverse()
        for name in order:
            cmd,env=names[name]
            time.sleep(.12)
            start=time.monotonic()
            p=subprocess.run(cmd,env=env,input=data,capture_output=True,timeout=60,check=True)
            wall=(time.monotonic()-start)*1000
            out,v=unpack(p.stdout,ids,4)
            if seq is None:seq=out
            require(out==seq and wall>v[2] and b"GPU Apple M3 Max" in p.stderr,"launch")
            if r>=0:
                results[name].append([wall,wall-v[2]])
                print("process",r,name,"wall outside_request_ms",round(wall,3),round(wall-v[2],3))
    report(results)


def report(results):
    ref=np.array(results["selected"])
    for name,data in results.items():
        x=np.array(data)
        print("review",name,"medians",*np.median(x,axis=0).round(3),
              "paired ratios",*np.median(ref/x,axis=0).round(4),
              "wins",*(x<ref).sum(axis=0),"of",len(x))


def main():
    snapshot()
    base=folder("long-candidate")
    audit(base)
    paths={"selected":rebuilt(base),"fixed":build(base,"fixed"),"fixedW":build(base,"fixedW")}
    ids=list(prompt(4096))
    ids[::127]=np.random.default_rng(272).integers(0,120000,len(ids[::127])).tolist()
    require(ids!=list(prompt(4096)),"fixture")
    cases=[ids,prompt(33),prompt(256),prompt(33)]
    gold=invoke(base,cases,4)
    require(gold[1].tobytes()==gold[-1].tobytes(),"control isolation")
    for name,root in paths.items():
        result=invoke(root,cases,4)
        require(gold.tobytes()==result.tobytes(),"rebuilt scores")
        print("PASS",name,"16 score rows",digest(result.tobytes()))
    names={k:worker(v) for k,v in paths.items()}
    times=bench(names,[ids],32,iterations=8,pause=.15)
    report({k:times[4096,k] for k in names})
    fresh(names)
    print("PASS rebuild, held-out score rows, 32-token histories and process trials")


if __name__=="__main__":main()
