"""Isolate worker switches with identical binaries and distinct fresh requests."""
from contextlib import ExitStack
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import sleep,perf_counter_ns
import json
import os
import subprocess
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from phase_stats import require as check

MODES=("base","timeline")


def run(busy):
    from phase_check import digest,image,logs,verify_images
    from match35_check import ask,cases
    verify_images()
    panel=cases()
    work=[]
    with TemporaryDirectory() as tmp,ExitStack() as stack:
        workers={}
        paths={}
        records={}
        for mode in MODES:
            exe=image("narrow")/("generate" if mode=="base" else "phase")
            print(mode,digest(exe))
            for i in (0,1):
                key=mode,i
                paths[key]=Path(tmp)/(mode+str(i))
                stream=stack.enter_context(paths[key].open("wb"))
                records[key]=[]
                workers[key]=stack.enter_context(subprocess.Popen([exe],cwd="/",stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE,stderr=stream,env=dict(os.environ,AIOS_PHASE=mode)))

        def issue(mode,i,row):
            key=mode,i
            out,times=ask({"compact":workers[key]},"compact",row)
            check(out==row[2],"switched greedy trajectory")
            values=times[:3]
            records[key].append((len(row[1]),len(out),values))
            return values

        try:
            for mode,i in workers:
                issue(mode,i,panel[6,1][i])
            for r in range(4):
                for slot,offset in enumerate((0,1,3,2)):
                    for j in range(2):
                        i=(j+r)%2
                        cond=(offset+r+2*i)%4
                        setup=panel[32,1][i]
                        mid,prefix,reference=panel[6,59][1-i]
                        middle=mid,prefix,reference[:33 if busy and cond>=2 else 1]
                        name,ids,out=panel[6,59][i]
                        check(ids!=middle[1],"distinct prompt")
                        for mode in (MODES if (r+slot+j)%2==0 else MODES[::-1]):
                            a=issue(mode,i,setup)
                            b=issue(mode,i^(cond%2),middle)
                            before=perf_counter_ns()
                            if not busy and cond>=2:sleep(.5)
                            delay=(perf_counter_ns()-before)/1e6
                            c=issue(mode,i,(name,ids,out[:33]))
                            work.append([r,mode,i,cond,delay,a,b,c])
                print("round",r,"load",os.getloadavg())
        finally:
            for p in workers.values():p.stdin.close()
            for key,p in workers.items():
                if p.wait(timeout=60):
                    print(key,paths[key].read_text()[-500:])
        for key,p in workers.items():
            rows=records[key]
            check(len(rows)==49 and p.returncode==0,"worker completion")
            expected=[(n,k,k,v[2]) for n,k,v in rows]
            stages=logs(paths[key].read_text().splitlines(),"narrow",key[0],expected)
            if key[0]=="timeline":
                for (_,_,values),phase in zip(rows,stages,strict=True):
                    values.extend(phase)
            print(key,"verified",len(rows),"IDs",sum(k for _,k,_ in rows))
    return work


def review(data,busy):
    check(len(data)==64,"triplet count")
    for mode in MODES:
        groups={}
        for r,m,i,cond,delay,a,b,c in data:
            if m!=mode:continue
            check((delay>=500)==(not busy and cond>=2),"idle interval")
            check(all(len(v)==(15 if m=="timeline" else 3) for v in (a,b,c)),"time fields")
            group=groups.setdefault(cond,{})
            check((r,i) not in group,"duplicate observation")
            group[r,i]=c
        for cond in range(4):
            group=groups[cond]
            check(set(group)=={(r,i) for r in range(4) for i in (0,1)},"factorial coverage")
            print(mode,cond,"target medians",*[round(median(col),5)
                  for col in zip(*group.values(),strict=True)])
        for j in (0,2):
            for label,index in ([("wall",0),("GPU",2)] if mode=="base" else
                                [("wall",0),("submit",8),("reset",10),("gap",11),("feedback",5)]):
                diff=[groups[j+1][k][index]-v[index] for k,v in groups[j].items()]
                print(mode,"long" if busy else "idle",int(j>0),label,"switch minus same ms",round(median(diff),5),
                      "positive",sum(x>0 for x in diff),"range",round(min(diff),5),round(max(diff),5))


def main(busy=False):
    if len(sys.argv)==2:
        lines=Path(sys.argv[1]).read_text().splitlines()
        check("Clean working tree" in lines and lines[-1]=="Suite exit=0","invalid trace")
        review([json.loads(s[5:]) for s in lines if s.startswith("work ")],busy)
    else:
        check(len(sys.argv)==1,"supply one trace")
        data=run(busy)
        for row in data:
            print("work",json.dumps(row,separators=(",",":"),allow_nan=False))
        review(data,busy)
        print("PASS identical worker pairs, distinct prompts, exact outputs and matched schedules")


if __name__=="__main__":
    main()
