"""Real DFlash2 windows. Reapply the same positions and compare scores inside the runner."""
from collections import defaultdict
from statistics import median
import os
import subprocess
import sys
from study import ROOT, PROMPTS, Text, check, environment, idle_required, load_snapshot


def summarize(lines,modes,rounds,count):
    hist=defaultdict(lambda:[0]*8)
    samples=defaultdict(dict)
    cases=[]
    for line in lines:
        w=line.split()
        if line.startswith("case "):
            _,prompt,n=w
            key=int(prompt),int(n)
            cases.append(key)
        elif line.startswith("hist "):
            n,layer,kind,*h=map(int,w[1:])
            check(n==key[1] and sum(i*f for i,f in enumerate(h,1))==n*8 and len(h)==8,"histogram")
            hist[n,kind]=[x+y for x,y in zip(hist[n,kind],h)]
        elif line.startswith("trial "):
            _,rnd,v,wall,gpu=w
            check(float(gpu)>0 and float(wall)>0,"timers")
            samples[key[1],int(v)][key[0],int(rnd)]=(float(wall),float(gpu))
    check(len(cases)==len(set(cases))==count,"case count")
    for (n,kind),h in sorted(hist.items()):
        total=sum(i*f for i,f in enumerate(h,1))
        pairs=sum(i//2*f for i,f in enumerate(h,1))
        print("routes",n,kind,h,"assignments",total,"pairs",pairs,"pair_saving_pct",
              round(100*pairs/total,2),"unique_saving_pct",round(100*(1-sum(h)/total),2))
    for n in sorted(set(k[1] for k in cases)):
        keys={(j,t) for j,w in cases if w==n for t in range(rounds)}
        for v in modes:
            data=samples[n,v]
            check(set(data)==keys,"pair coverage")
            if not rounds:
                continue
            ref=samples[n,modes[0]]
            ratios=[ref[k][1]/data[k][1] for k in keys]
            print("time",n,v,"median_wall_gpu_ms",*[round(median(a),3) for a in zip(*data.values())],
                  "paired_gpu_ratio",round(median(ratios),4),"wins",sum(x>1 for x in ratios),"/",len(keys))


def main(stage):
    modes,rounds,widths={
        "combo":([0,28,31,60,63],5,[2,4,8]),
        "tails":([0,28,31,60,63],0,[3,5,6,7]),
        "shared-weights":([0,4,8,16,28],5,[2,4,8]),
        "expert-pairs":([0,2,3],6,[2,4,8]),"routes":([0,1],0,[2,4,8])}[stage]
    tok=Text()
    prompts=PROMPTS
    if stage=="combo":
        prompts=["In winter the trees", "Write a Python function that finds the maximum element.",
                 "A lighthouse keeper saw something unexpected one morning when"]
    if stage=="tails":
        prompts=["The reason a shadow moves during the day is"]
    cases=[(j,n,tok.encode(s)) for j,s in enumerate(prompts) for n in widths]
    print("prompts",prompts)
    env=environment("batch")
    idle_required()
    load_snapshot()
    lines=[]
    with subprocess.Popen([ROOT/"windows",os.environ["Q4_MODEL"]],env=env,text=True,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        for j,n,ids in cases:
            idle_required()
            header=f"case {j} {n}"
            print(header)
            lines.append(header)
            proc.stdin.write(f"{n} {rounds} "+",".join(map(str,modes))+" "+" ".join(map(str,ids))+"\n")
            proc.stdin.flush()
            while True:
                line=proc.stdout.readline()
                check(bool(line),"window failed")
                print(line,end="")
                lines.append(line.strip())
                if line.startswith("done "):
                    break
            idle_required()
        proc.stdin.close()
        check(proc.wait()==0,"runner failed")
    load_snapshot()
    summarize(lines,modes,rounds,len(cases))


if __name__=="__main__":
    main(sys.argv[1])
