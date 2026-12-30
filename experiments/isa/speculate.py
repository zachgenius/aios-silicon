"""E256–257. Verify prompt-derived candidates and measure memory in fresh processes."""
from branch import (BASE, ISA, ENV, FLAGS, EXTRA, folder, np, digest, require, snapshot, prompt,
                    invoke, run, tempfile, subprocess, Path, sys)

def build(tmp,name):
    root=folder("branch-trial")
    target=tmp/name
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-ffp-contract=off","-fobjc-arc",
                    *FLAGS,*EXTRA,"-framework","Metal","-framework","Foundation",
                    "-iquote",root,ISA/(name+".mm"),"-o",target],check=True,timeout=90)
    print("binary",name,digest(target.read_bytes()))
    return target

def test(exe,label,ids):
    wire=np.array(ids,"<u4").tobytes()
    print("fixture",label,digest(wire))
    def execute(mode):
        p=subprocess.run([exe,BASE,mode],input=wire,capture_output=True,timeout=120,env=dict(ENV,AIOS_TAIL="auto"))
        log=p.stderr.decode()
        require(not p.returncode and "Apple M3 Max" in log and "policy=native" in log,log[-500:])
        print("\n".join(s for s in log.splitlines() if s.startswith(("prime ","bytes "))))
        return p.stdout
    gold=invoke(BASE,[ids],32).tobytes()
    require(execute("scores")==gold*3,"score disagreement")
    print("exact",label,"32 scores x 3",digest(gold))
    timings={0:[],4:[],8:[]}
    counts={}
    for row in execute("time").decode().splitlines():
        kind,r,*fields=row.split()
        r=int(r)
        if kind=="trial":
            mode=0
            wall,gpu=fields[2:4]
            require(len(fields[5:])==32,"history")
        else:
            require(kind=="verify","clock")
            width,wall,gpu,*nums=fields
            mode=int(width)
            require(counts.setdefault(mode,nums)==nums,"counts")
        if r<0:continue
        require(len(timings[mode])==r and float(wall)>=float(gpu)>0,"pair")
        timings[mode].append(float(wall))
        print("trial",label,r,mode,wall,gpu)
    for m,values in timings.items():
        require(len(values)==6,"coverage")
        print("summary",label,m,"submits rows offered accepted",*counts.get(m,[1,32,0,0]),
              "median wall ms",round(np.median(values),4),"paired speedup",
              round(np.median(np.array(timings[0])/values),4),"wins",sum(np.array(timings[0])>values))

if __name__=="__main__":
    snapshot()
    stage,=sys.argv[1:]
    with tempfile.TemporaryDirectory(dir="build/isa") as tmp:
        if stage=="branch_verify":
            exe=build(Path(tmp),"speculate")
            test(exe,"question",prompt(4097))
            test(exe,"repeat",prompt(4352)[:4097])
            print("PASS verified histories and full score rows, 64 target-row ceiling")
        elif stage=="branch_memory":
            root=folder("branch-trial")
            new=Path(tmp)
            build(new,"branch")
            for b in (1,2,4,8):
                run(new,4096,b,8,"solo" if b==1 else "memory",root)
            print("archive bytes",sum(p.stat().st_size for p in root.glob("branch*") if p.is_file()))
            print("PASS memory samples in independent workers")
        else:raise ValueError(stage)
