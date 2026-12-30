"""E141. Measure both paths in one process after balanced warmups."""
from statistics import median
import subprocess
import sys
import numpy as np
from paired import compare,check


def panel(name,modes):
    option={"PD":"--compare","DR":"--compare-reuse","PR":"--compare-final"}[modes]
    exe,count,a,b,aba=compare(name)
    size=len(aba)//3
    # One balanced four-pair warmup, six timed blocks. Both rows see both orders.
    plan=[(j%2,modes if j%4 in (0,3) else modes[::-1]) for j in range(28)]
    payload=b"".join(mode.encode()+(a,b)[i] for i,order in plan for mode in order)
    expected=b"".join(aba[i*size:(i+1)*size] for i,_ in plan for _ in range(2))
    p=subprocess.run([exe,option],input=payload,capture_output=True,cwd="/",timeout=120)
    check(p.returncode==0 and p.stdout==expected,"timed output drift")
    lines=p.stderr.decode().splitlines()
    if "R" in modes:
        check(lines[1].startswith("reserved="),"reserve")
        print(lines.pop(1))
    check(len(lines)==58 and f"jobs=56 matrices={56*count} " in lines[-1]
          and f"submissions={56*count} waits={56*count}" in lines[-1],"command counts")
    print(name,"pair input path total_ms pack_ms gpu_ms packed_bytes peak_temp_bytes submissions dispatches")
    pairs=[]
    for j,(i,order) in enumerate(plan):
        pair={}
        for mode,line in zip(order,lines[1+2*j:3+2*j],strict=True):
            tag,path,*cells=line.split()
            check(tag=="sample" and path==mode,"order")
            row=list(map(float,cells))
            check(len(row)==7 and np.isfinite(row).all() and min(row)>=0 and row[0]>0
                  and row[5]==count and row[6]==(6 if count==1 else 118),"sample")
            check((row[1]==row[3]==0) if mode!="P" else row[1]>0 and row[3]>0,"packing")
            pair[mode]=row
            print(j-4,i,path,*cells)
        if j>=4:
            pairs.append(pair)
    print(name,lines[-1])
    for mode in modes:
        rows=np.array([pair[mode] for pair in pairs])
        check(np.all(rows[:,3:]==rows[0,3:]),"byte counts")
        print(name,mode,"medians",*np.median(rows,axis=0).tolist(),
              "wall p10/p90",*np.percentile(rows[:,0],[10,90]).tolist())
    ratios=[p[modes[0]][0]/p[modes[1]][0] for p in pairs]
    print(name,"median paired speedup",median(ratios),modes[1],"wins",sum(r>1 for r in ratios),"/",len(ratios))
    print("PASS",name,"56 requests exact including 8 warmup requests")


if __name__=="__main__":
    for name in ("projection","encoder"):
        panel(name,sys.argv[1] if len(sys.argv)>1 else "PD")
