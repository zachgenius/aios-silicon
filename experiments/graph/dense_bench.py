"""E276. Resident, paired strict-archive measurements with all outputs checked."""
from contextlib import ExitStack
import random
import time

from test_dense import CAP,Path,check,fingerprint,validate,cases,run,subprocess,tempfile,np


def worker(stack,root):
    # Build the same host with two clocks around its single command.
    folder=Path(stack.enter_context(tempfile.TemporaryDirectory(dir=CAP))).resolve()
    for src in root.iterdir():
        if src.suffix in (".metallib",".archive") or src.name=="data.bin":
            (folder/src.name).hardlink_to(src)
    exe=folder/"meter"
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-ffp-contract=off","-fobjc-arc",
                    "-DAIOS_FORWARD_METER","-framework","Metal","-framework","Foundation",
                    "-iquote",root,Path(__file__).with_name("run.mm"),"-o",exe],check=True,timeout=60)
    print("meter",fingerprint(exe.read_bytes()))
    return stack.enter_context(subprocess.Popen([exe,"gpu"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                                stderr=subprocess.PIPE))


def panel(name,options=("indexed","dense"),rounds=18,extra=None,base=None,samples=None):
    if base is None:base=Path((CAP/("matrix-"+name)).read_text().strip())
    print("panel",name,base)
    roots={key:base/key for key in options}
    if extra:roots.update(extra)
    if samples is None:samples=cases(name,274)
    gold={}
    meta=None
    for key,root in roots.items():
        m=validate(root)
        if meta is None:
            meta=m
            payloads=[b"".join(s[v["name"]].tobytes() for v in m["inputs"]) for s in samples]
            width=sum(x["bytes"] for x in m["outputs"])
            wire=b"".join(payloads+[payloads[0]])
            print("fixture",fingerprint(wire),"output bytes",width)
        for field in ("inputs","outputs","memory","weights_sha256","dispatches"):
            check(meta[field]==m[field],field)
        blob=run(root,wire)
        check(len(blob)==4*width and blob[:width]==blob[-width:],"baseline records")
        gold[key]=[fingerprint(blob[i*width:(i+1)*width]) for i in range(3)]
        print("oracle",key,fingerprint(blob))
    rng=random.Random(276)
    order=list(roots)
    results={key:[] for key in roots}
    check(rounds+3<=64 and rounds%6==0,"balanced schedule")
    with ExitStack() as stack:
        jobs={k:worker(stack,v) for k,v in roots.items()}
        try:
            for j in range(-3,rounds):
                if j%2==0:rng.shuffle(order)
                else:order.reverse()
                slot=j%3
                for key in order:
                    p=jobs[key]
                    start=time.monotonic()
                    p.stdin.write(payloads[slot])
                    p.stdin.flush()
                    header=p.stdout.read(16)
                    check(len(header)==16,"short response")
                    engine,gpu=np.frombuffer(header,"<f8")
                    blob=p.stdout.read(width)
                    wall=1000*(time.monotonic()-start)
                    check(0<gpu<=engine+.05 and 0<engine<=wall+.05 and
                          fingerprint(blob)==gold[key][slot],"timer or data drift")
                    if j>=0:
                        results[key].append([engine,gpu,wall])
                        print("trial",name,j,key,*np.round([engine,gpu,wall],6))
        finally:
            for p in jobs.values():p.stdin.close()
        for p in jobs.values():
            log=p.stderr.read().decode()
            check(p.wait(timeout=30)==0 and "Apple M3 Max" in log and
                  f"jobs={rounds+3} submissions={rounds+3} waits={rounds+3}" in log,log[-512:])
    baseline=np.array(results[options[0]])
    for key,x in results.items():
        x=np.array(x)
        print("median engine gpu client ms",name,key,*np.median(x,axis=0).round(5),
              "paired ratios",*np.median(baseline/x,axis=0).round(4),
              "wins",*(x<baseline).sum(axis=0),"of",rounds)
    print("PASS all timed and warmup outputs match respective verified workers")


def main():
    for name in ("encoder","image","decoder"):panel(name)


def bias():
    from test_dense import contract,forward
    contract()
    for name in ("encoder","image"):
        folder=forward(name,variant="bias")
        panel(name,extra={"bias":folder})


def tiles():
    from test_dense import forward
    for name in ("encoder","image"):
        images={f"tile{n}":forward(name,variant=n) for n in (8,16)}
        panel(name,extra=images)


if __name__=="__main__":
    import sys
    {"matrix_time":main,"matrix_bias":bias,"matrix_tiles":tiles}[sys.argv[1]]()
