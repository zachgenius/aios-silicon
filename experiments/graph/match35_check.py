"""E368. Check device placement and exact trajectories before timing."""
from contextlib import ExitStack,contextmanager
from hashlib import sha256
from pathlib import Path
import json
import subprocess
import sys
from time import perf_counter_ns

sys.path.insert(0,str(Path(__file__).resolve().parent))
from match35_convert import BASE,MODEL,digest
from hybrid_validate import FAST,DISABLED,references
from hybrid_replay import check,packet
from tile_link import image

ENGINES = ("planned","compact","default","f32")
EXE = BASE/"control"


def build():
    print(subprocess.check_output(["llama-cli","--version"],stderr=subprocess.STDOUT,text=True).strip()[-240:])
    cmd = ["xcrun","clang++","-std=c++20","-O3"]
    for lib in ("llama.cpp","ggml"):
        p = Path("/opt/homebrew/opt")/lib
        cmd += ["-I"+str(p/"include"),"-L"+str(p/"lib")]
    subprocess.run([*cmd,Path(__file__).with_name("match35.cpp"),"-lllama","-lggml","-lggml-base","-o",EXE],
                   check=True,timeout=90)
    print(subprocess.check_output(["otool","-L",EXE],text=True).strip())


def cases():
    raw = (Path(Path("build/capture/draft-panel").read_text().strip())/"panel.json").read_bytes()
    check(sha256(raw).hexdigest()=="002971578b6815f43044a57060c565548f64c158098e5b7b5a3760f078b99c7a","held panel")
    groups = {}
    for n,k in ((6,1),(6,59),(32,1),(32,33),(64,1)):
        groups[n,k] = []
    for i,seq in enumerate(references()):
        for (n,k),rows in groups.items():
            rows.append((f"E336-{i}",seq[:n],seq[n:n+k]))
    groups["held"] = [(c["name"],c["ids"],c["goal"]) for c in json.loads(raw)["cases"] if c["panel"]=="held"]
    check(len(groups["held"])==8,"held count")
    return groups


def report_log(log,external):
    lines = log.read_text().splitlines()
    if not external:
        print(*lines[-3:])
        return
    markers = ("offloaded ","control mode=","flash_attn ","Flash Attention","KV buffer size",
               "recurrent state","Metal :","using device","compute buffer size","Recurrent state")
    for line in lines:
        if any(s in line for s in markers):
            print(line[:240])
    check(any("offloaded 25/25" in s for s in lines) and any("M3 Max" in s for s in lines),"Metal placement")


@contextmanager
def workers(engines=ENGINES):
    check(sys.flags.isolated and sys.flags.no_site,"use isolated Python")
    print("GGUF",digest(MODEL))
    with ExitStack() as stack:
        processes = {}
        logs = {}
        for key in engines:
            cmd = [FAST] if key=="planned" else [image(4,"compact")/"generate"] if key=="compact" else [EXE,MODEL,key]
            cmd = [str(p.resolve()) if isinstance(p,Path) else p for p in cmd]
            print(key,"binary",digest(Path(cmd[0])))
            logs[key] = BASE/(key+".log")
            stream = stack.enter_context(logs[key].open("wb"))
            p = stack.enter_context(subprocess.Popen(cmd,cwd="/",stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=stream))
            processes[key] = p
        try:
            yield processes
        finally:
            for p in processes.values():
                p.stdin.close()
            for key,p in processes.items():
                rc = p.wait(timeout=60)
                if rc:
                    print(key,"exit",rc,logs[key].read_text()[-750:])
                check(rc==0,"worker "+key)
                report_log(logs[key],key not in ENGINES[:2])


def ask(workers,key,row):
    _,ids,gold = row
    data = packet(ids,len(gold),64,DISABLED)
    p = workers[key]
    start = perf_counter_ns()
    p.stdin.write(data)
    p.stdin.flush()
    line = p.stdout.readline()
    wall = (perf_counter_ns()-start)/1e6
    fields = line.split()
    check(len(fields)==4+len(gold),"response "+key)
    a,b,c,d = map(float,fields[:4])
    if key in ENGINES[:2]:
        check(a==1 and b==len(ids)+len(gold)-1,"AIOS cursor")
        stats = [wall,c,d,0.,0.]
    else:
        stats = [wall,a,b,c,d]
    out = list(map(int,fields[4:]))
    check(min(stats[:3])>0 and all(0<=x<248320 for x in out),"worker result")
    return out,stats


def main():
    build()
    panel = cases()
    with workers() as procs:
        for key in ENGINES:
            matches = 0
            for shape,rows in panel.items():
                for row in rows:
                    out,_ = ask(procs,key,row)
                    gold = row[2]
                    j = next((i for i,(a,b) in enumerate(zip(gold,out,strict=True)) if a!=b),len(out))
                    print(key,shape,row[0],"prefix",j,"of",len(gold),
                          "exact" if j==len(out) else ("expected/observed",gold[j],out[j]))
                    matches+=int(out==gold)
                    check(out==gold or key in ENGINES[2:],"AIOS drift")
            print(key,"exact requests",matches,"of",sum(map(len,panel.values())))
    print("PASS compatibility panel. Report divergences separately.")


if __name__=="__main__":
    main()
