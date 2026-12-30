"""E225. Time actual nested DFlash2 inputs. Each run checks all serial scores and routes."""
import math,os,subprocess
from statistics import median
from study import PROMPTS,ROOT,Text,environment,check,idle_required,load_snapshot

def main():
    tok=Text()
    idle_required()
    load_snapshot()
    times={}
    rounds=6
    with subprocess.Popen([ROOT/"curve",os.environ["Q4_MODEL"]],stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,text=True,env=environment("batch")) as p:
        for j,text in enumerate(PROMPTS):
            idle_required()
            ids=tok.encode(text)
            print("case",j,ids)
            p.stdin.write(" ".join(map(str,[rounds,*ids]))+"\n")
            p.stdin.flush()
            for line in p.stdout:
                print(line,end="")
                if line=="done\n":break
                if not line.startswith("sample "):continue
                _,i,n,v,wall,gpu=line.split()
                key=j,int(i),int(n),int(v)
                check(key not in times and 0<float(gpu)<=float(wall) and math.isfinite(float(wall)),"clock")
                times[key]=float(wall),float(gpu)
            else:raise ValueError("missing results")
        p.stdin.close()
        check(p.wait(timeout=15)==0,"worker")
    idle_required()
    load_snapshot()
    check(len(times)==len(PROMPTS)*rounds*12,"coverage")
    for n in range(1,9):
        def samples(v,k):
            return [times[j,r,n,v][k] for j in range(len(PROMPTS)) for r in range(rounds)]
        for v in ([63] if n<5 else [63,127]):
            wall,gpu=samples(v,0),samples(v,1)
            if n==1:base=median(wall)
            ratios=[x/y for x,y in zip(samples(63,0),wall)]
            print("width",n,"mask",v,"median wall GPU ms",median(wall),median(gpu),
                  "cost vs one",round(median(wall)/base,3),"speedup vs 63",round(median(ratios),3),
                  "wins",sum(x>1 for x in ratios),"of",len(ratios))
    print("PASS serial logits and all layer routes")

if __name__=="__main__":main()
