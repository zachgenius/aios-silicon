"""E146. Alternate residency policies in one process. Verify every timed result."""
import sys
from statistics import median
import numpy as np
from check_resident import verify,run,check


def panel(name):
    keys="RMEF" if name=="encoder" else "RF"
    exe,waits,inputs,outputs=verify(name,keys)
    n=len(outputs["R"])//3
    for key in keys[1:]:
        pair="R"+key
        sequence=[(idx%2,c) for idx in range(28)
                  for c in (pair if idx%4 in (0,3) else pair[::-1])]
        payload=b"".join(c.encode()+inputs[i] for i,c in sequence)
        raw,rows=run(exe,payload,"stream")
        check(len(rows)==56 and raw==b"".join(outputs[c][i*n:(i+1)*n] for i,c in sequence),"timed drift")
        print("panel",name,pair,"pair input mode wall_ms gpu_ms products dispatches waits")
        for j,((i,c),r) in enumerate(zip(sequence,rows,strict=True)):
            check(len(r)==6 and r[0]==c and int(r[3])==waits["R"] and int(r[5])==waits[c],"counts")
            check(int(r[4])>=int(r[3]) and 0<float(r[1])<60000 and 0<float(r[2])<60000,"timing")
            print(j//2-4,i,*r)
        times={}
        for c in pair:
            samples=[r for r in rows[8:] if r[0]==c]
            times[c]=np.array([float(r[1]) for r in samples])
            check(len(samples)==24 and len({r[4] for r in samples})==1,"sample count")
            print(name,pair,c,"median ms",median(times[c]),"p10/p90",*np.percentile(times[c],[10,90]),
                  "median GPU ms",median(float(r[2]) for r in samples),
                  "dispatches",samples[0][4],"waits",waits[c])
        ratios=times["R"]/times[key]
        print(name,pair,"median paired speedup",median(ratios),"wins",int((ratios>1).sum()),"/ 24")
        print("PASS",pair,"56 timed requests including 8 warmups match per-mode bytes")


if __name__=="__main__":
    panel(sys.argv[1])
