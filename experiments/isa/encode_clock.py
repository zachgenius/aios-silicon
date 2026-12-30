"""E186. Measure time spent filling Metal compute encoders, excluding commits and waits."""
from statistics import median
import subprocess
from attention_verify import settings,record,prompt,digest,check
from probes import folder
from perf_window import idle_required


def main():
    idle_required()
    exe=folder("scheduled")/"clocked"
    data=record(prompt(4096),64)
    print("host",digest(exe.read_bytes()),"payload",digest(data))
    p=subprocess.run([exe,"generate"],input=data*5,env=dict(settings(512),AIOS_SEGMENT="16"),
                     capture_output=True,timeout=120)
    msg=p.stderr.decode()
    check(p.returncode==0 and "Apple M3 Max" in msg,msg[-500:])
    clocks=[s.split()[1:] for s in msg.splitlines() if s.startswith("encoding ")]
    ids=None
    times=[]
    for j,(line,enc) in enumerate(zip(p.stdout.splitlines(),clocks,strict=True)):
        f=line.split()
        check(list(map(int,f[:3]))==[4096,64,17] and len(f)==71,"request")
        if ids is None:
            ids=f[7:]
            print("IDs",list(map(int,ids)))
        check(ids==f[7:],"repeat")
        a,b,g,h=map(float,f[3:7])
        x,y=map(float,enc)
        check(0<x<a and 0<y<b-a and 0<g<h,"timers")
        row=(x,y,g,h-g,a,b-a)
        print("trial",j-1,*row)
        if j:times.append(row)
    check(len(times)==4,"count")
    print("median encode, GPU, wall ms each prefill then decode",*map(median,zip(*times)))
    idle_required()
    print("PASS warmup and four measured requests, 17 submissions and identical IDs")


if __name__=="__main__":
    main()
