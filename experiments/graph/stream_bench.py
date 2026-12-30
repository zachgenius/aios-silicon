"""Compare full vocabulary Qwen3 generation with identical inputs and fixed work."""
from contextlib import ExitStack,contextmanager
from hashlib import sha256
from pathlib import Path
from select import select
from statistics import median
from tempfile import TemporaryDirectory
from threading import Event,Thread
from time import perf_counter
import json
import re
import subprocess
import sys

from ir import check
from long_bench import build_controls
from reason import verify,worker,digest
from test_window import prompt,record


@contextmanager
def load_monitor():
    stop = Event()
    start = perf_counter()
    def sample():
        while True:
            output = subprocess.check_output(["ioreg","-r","-c","AGXAccelerator","-l"])
            readings = re.findall(rb'"(Device|Renderer|Tiler) Utilization %"=(\d+)',output)
            print("gpu_load",round(perf_counter()-start,2),{k.decode():int(v) for k,v in readings})
            if stop.wait(1.25):
                return
    thread = Thread(target=sample)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def trial(p,mode,ids,count):
    external = mode=="llama"
    data = ((f"{count} {len(ids)} "+" ".join(map(str,ids))+"\n").encode()
            if external else record(ids,count))
    start = perf_counter()
    p.stdin.write(data)
    p.stdin.flush()
    check(select([p.stdout],[],[],120)[0],"timeout")
    row = p.stdout.readline(8192).split()
    ms = (perf_counter()-start)*1000
    if external:
        first,total,*tokens = row
    else:
        n,k,sub,first,total,_,_,*tokens = row
        check((int(n),int(k))==(len(ids),count),"response")
        if mode=="single":
            check(int(sub)==1,"submission")
    out = list(map(int,tokens))
    check(len(out)==count,"count")
    return out,[ms,float(first),float(total)-float(first)]


def compare(commands,cases,orders=2,*,mirror=False):
    expected = {}
    with ExitStack() as stack:
        live = {}
        warm = max(cases,key=lambda z: len(z[1]))
        for name,cmd in commands.items():
            start = perf_counter()
            p = stack.enter_context(worker(cmd))
            mode = "llama" if name in ("llama","llama_f32") else cmd[-1]
            live[name] = p,mode
            out,_ = trial(p,mode,warm[1],warm[2])
            print("startup_ms",name,round((perf_counter()-start)*1000,3),digest(cmd[0]))
            check(out==expected.setdefault((name,warm[0]),out),"startup")
        for rep in range(orders):
            for i,(case,ids,count) in enumerate(cases[::(-1 if rep%2 else 1)]):
                names = list(commands)
                index = len(cases)-1-i if mirror and rep%2 else i
                j = (index+rep//2)%len(names)
                names = (names[j:]+names[:j])[::(-1 if rep%2 else 1)]
                results = {}
                for name in names:
                    out,times = trial(*live[name],ids,count)
                    check(out==expected.setdefault((name,case),out),"repeat drift "+name)
                    results[name] = [round(x,4) for x in times]
                base = expected["original",case]
                match = {name:sum(a==b for a,b in zip(base,expected[name,case])) for name in commands}
                print("trial",rep,case,len(ids),count,json.dumps(results),"agreement",match)
                check(all(m==count for k,m in match.items() if k not in ("llama","llama_f32")),"native token drift")
                if not rep:
                    print("fixture",case,sha256(record(ids,count)).hexdigest(),"native",base,
                          "llama",expected.get(("llama",case)))
                    if "llama_f32" in commands:
                        print("f32_ids",case,expected["llama_f32",case])
    print("PASS stable native trajectories",len(cases),orders)


def cases():
    return [(str(n),prompt(n),32) for n in (32,128,512,4096)]


if __name__=="__main__":
    image,compiler = [Path(x).resolve() for x in sys.argv[1:3]]
    mode = sys.argv[3]
    verify(image)
    with TemporaryDirectory(dir="build/capture") as where:
        tmp = Path(where).resolve()
        build_controls(tmp)
        commands = dict(original=[image/"window","generate"],llama=[tmp/"default"])
        tests = cases()
        rounds = 2
        if mode=="baseline":
            commands["single"] = [image/"window","single"]
        elif mode=="tiles":
            from stream_build import build
            for width in (32,16):
                name = "tile"+str(width)
                commands[name] = [build(image,compiler,tmp/name,width),"generate"]
            tests = [(str(n),prompt(n),1) for n in (32,128,257,512)]
            rounds = 4
        elif mode=="vectors":
            from stream_build import build
            for outputs in (2,4,8):
                name = "group"+str(outputs)
                commands[name] = [build(image,compiler,tmp/name,32,outputs),"generate"]
            tests = [(str(n),prompt(n),32) for n in (32,512)]
            rounds = 4
        elif mode=="packed":
            from stream_build import build
            gpu = Path(sys.argv[4]).resolve()
            commands["packed"] = [build(image,compiler,tmp/"packed",16,4,gpu),"generate"]
            commands["direct"] = [build(image,compiler,tmp/"direct",16,4),"generate"]
            tests = [(str(n),prompt(n),16) for n in (32,128,512)]
            rounds = 4
        elif mode=="stage":
            from stream_build import build
            gpu = Path(sys.argv[4]).resolve()
            for width,stage in ((16,False),(16,True),(32,True)):
                name = ("stage" if stage else "packed")+str(width)
                commands[name] = [build(image,compiler,tmp/name,width,4,gpu,stage),"generate"]
            tests = [(str(n),prompt(n),1) for n in (32,128,256,512)]
            rounds = 4
        elif mode=="head":
            from stream_build import build
            gpu = Path(sys.argv[4]).resolve()
            for group in (1,2,4):
                name = "head"+str(group)
                commands[name] = [build(image,compiler,tmp/name,16,4,gpu,True,group),"generate"]
            tests = [("step",[21718],16),("medium",prompt(256),16)]
            rounds = 6
        else:
            raise ValueError(mode)
        with load_monitor():
            compare(commands,tests,rounds)
