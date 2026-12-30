"""Probe the frozen E91 image by repeating non-aliasing dispatches in place."""
import hashlib
from pathlib import Path
import re
from statistics import median
import struct
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"q4"))
from load_guard import idle_required

image=Path(Path("build/capture/perf/current").read_text().strip())
source=(image/"graph.inc").read_bytes()
digest=hashlib.sha256(source).hexdigest()
print("frozen E91 graph",digest)
if digest!="147a8848f5a181ed3a4d9524d6a0f09bf4d84387adeb4cae4366c3fb6acb678b":
    raise ValueError("expected the 16-position E91 BF16 control")
# Kernel numbers are specific to the pinned binary. Index copies are excluded.
groups={"projection_1024x1024":[18],"projection_2048x1024":[13],
        "projection_1024x2048":[37],"projection_3072x1024":[38],
        "projection_1024x3072":[40],"vocab":[41],"means":[9,14],"attention":[33,35,36]}
groups["rest"]=sorted(set(range(42))-{30}-set(sum(groups.values(),[])))
calls=[int(k) for k in re.findall(rb"\{(\d+),\d+,\d+,\{",source)]
if len(calls)!=1780:
    raise ValueError("dispatch count")
print("dispatch counts",{k:sum(calls.count(n) for n in v) for k,v in groups.items()},"stores",calls.count(30))
subprocess.run(["xcrun","clang++","-std=c++20","-O2","-ffp-contract=off","-fobjc-arc",
                "-framework","Metal","-framework","Foundation","-DAIOS_BENCHMARK","-DAIOS_PROFILE",
                "-iquote",image,"experiments/graph/run.mm","-o",image/"probe"],check=True)
rows={k:[] for k in groups}
base=[]
for trial in range(3):
    idle_required()
    keys=list(groups)
    keys=keys[trial*3:]+keys[:trial*3]
    with subprocess.Popen([image/"probe","gpu"],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
        def measure(mask):
            p.stdin.write(struct.pack("<IIqQ",0,1,785,mask))
            p.stdin.flush()
            token,wall,gpu,encode=p.stdout.readline().split()
            return int(token),float(gpu)
        expected,_=measure(0)
        for k in keys:
            mask=sum(1<<i for i in groups[k])
            times=[]
            for m in [0,mask,mask,0]:
                token,t=measure(m)
                if token!=expected or t<=0:
                    raise ValueError(k)
                times.append(t)
            base.extend((times[0],times[3]))
            delta=(times[1]+times[2]-times[0]-times[3])/6
            rows[k].append(delta)
            print(trial,k,"gpu_ms",times,"increment_per_copy",round(delta,4))
        p.stdin.close()
        if p.wait()!=0:
            raise ValueError("probe")
print("median control ms",median(base))
for k,v in sorted(rows.items(),key=lambda x:-median(x[1])):
    print("median extra ms",k,round(median(v),4))
print("PASS three rotated ABBA panels, greedy ID",expected)
