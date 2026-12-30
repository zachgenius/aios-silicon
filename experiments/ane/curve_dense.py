"""E226–227. Compile and time known causal positions with exact serial validation."""
import re, random
from statistics import median
from proposal import (BASE,FLAGS,ENV,Path,np,require,tempfile,subprocess,digest,record,prompt,snapshot)
from four import lower,linked,kernels,FMA

def grid(source,setup):
    sig="uint i [[thread_position_in_grid]]){"
    require(source.count(sig)==1,"grid ABI")
    return source.replace(sig,"uint2 gid [[thread_position_in_grid]]){uint i=gid.x;"+setup+"\n")

def sources(root):
    code=[]
    for n in range(2,9):
        lower(root,n)
        x=(root/"four.metal").read_text()
        if n>2:x=x[x.index("kernel void multi"):]
        code.append(x.replace("kernel void multi",f"kernel void w{n}_"))
    src=(BASE/"graph.inc").read_text()
    top,base=[int(re.search(key+r"=(\d+)",src)[1]) for key in ("stateBase","weights")]
    pitch=top-base
    actions,calls=linked(BASE,False)
    seen=set()
    shaders=dict(kernels(BASE/"graph.inc"))
    for (op,_,_),c in zip(actions,calls,strict=True):
        i,_,argc,_,*args=c
        if op or FMA in shaders[i]:continue
        mask=sum(1<<j for j in range(argc) if args[j]>=base)
        if (i,mask) in seen:continue
        seen.add((i,mask))
        body=shaders[i].split("kernel void probe(")[1]
        setup=f"o+=gid.y*{pitch//4};"
        for j,name in enumerate("abc"[:argc]):
            if mask>>j&1:
                match=re.search(r"device (long|float)\* "+name+r" \[\[buffer\("+str(j)+r"\)\]\]",body)
                require(match,"operand type")
                setup+=f"{name}+=gid.y*{pitch//(8 if match[1]=='long' else 4)};"
        code.append(grid(f"kernel void s{i}_{mask}("+body,setup))
    # Each row appends to its own position. An earlier row must skip the
    # last segment if only later rows in the group have reached it.
    isa=Path("experiments/isa")
    put=(isa/"join_cache.metal").read_text()
    code.append(put[put.index("struct Params"):put.index("kernel void")])
    merge,attention=(isa/"single.metal").read_text().split("#ifdef MERGE")[1].split("#else")
    code.append("#define WIDTH 16\n#define CACHE float4")
    for src,name,offset in (
        (put,"putRows",f"a+=gid.y*{pitch//4};b+=gid.y*{pitch//4};"),
        (attention.split("#endif")[0],"attendRows",
            f"if(i/32>=z.kv*z.parts)return;q+=gid.y*{pitch//16};out+=gid.y*z.k;"),
        (merge,"mergeRows",f"input+=gid.y*z.k;out+=gid.y*{pitch//16};")):
        body=src[src.index("kernel void"):].replace("void probe","void "+name).replace("Params& z","Params& arg")
        code.append(grid(body,"Params z=arg;z.start+=gid.y;z.n+=gid.y;z.parts=(z.n+15)/16;"+offset))
    return code,len(seen)

def compile_curve(root):
    code,functions=sources(root)
    path=root/"curve.metal"
    path.write_text("\n".join(code))
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-fobjc-arc","-ffp-contract=off",*FLAGS,
                    "-DAIOS_JOIN_KV","-framework","Metal","-framework","Foundation","-iquote",BASE,
                    "experiments/ane/curve_dense.mm","-o",root/"curve"],check=True)
    print("grid functions",functions,"source",digest(path.read_bytes()),"binary",digest((root/"curve").read_bytes()))

def pack(nums):
    return np.array(nums,"<u4").tobytes()

def test(root,cases,rounds=6):
    wire=bytearray()
    jobs=[]
    for ids,count,plans in cases:
        ref=subprocess.run([BASE/"window","scores"],input=record(ids,count+1),env=ENV,
                           capture_output=True,check=True,timeout=90).stdout
        values=np.frombuffer(ref,"<f4").reshape(count+1,151936)
        require(np.isfinite(values).all(),"finite scores")
        wire+=pack([len(ids),count,*ids,*values.argmax(axis=1)])+ref[151936*4:]
        print("case",len(ids),count,"prompt",digest(pack(ids)),"scores",digest(ref),"plans",plans)
        rng=random.Random(226)
        order=list(plans)
        for t in range(-1,rounds):
            if t%2==0:rng.shuffle(order)
            else:order.reverse()
            for label in order:
                plan=plans[label]
                jobs.append((len(ids),t,label,sum(c%10 for c in plan)))
                wire+=pack([len(plan),*plan])
        wire+=pack([0])
    p=subprocess.run([root/"curve",BASE],input=wire,capture_output=True,timeout=180,env=ENV)
    if p.returncode:print(p.stderr.decode()[-1750:])
    require(p.returncode==0,"worker")
    data={}
    samples=[line.split() for line in p.stdout.decode().splitlines() if line.startswith("sample ")]
    for (n,t,label,k),(_,rows,w,g) in zip(jobs,samples,strict=True):
        require(int(rows)==k and 0<float(g)<=float(w)<5000,"sample")
        if t>=0:
            data.setdefault((n,label),[]).append((float(w),float(g)))
            print("sample",n,t,label,k,w,g)
    print("PASS all logits and IDs vs deployed serial worker",len(jobs),"schedules including warmups")
    return data

def profile(root):
    codes=[1,*range(2,9),*range(12,19)]
    cases=[(prompt(n),8,{c:[c] for c in codes}) for n in (31,4096)]
    samples=test(root,cases)
    profiles={}
    for n in (31,4096):
        wall={c:median(w for w,g in samples[n,c]) for c in codes}
        profiles[n]=wall
        for c in codes:
            print("profile",n,c,"wall GPU ms",round(wall[c],4),round(median(g for w,g in samples[n,c]),4),
                  "vs one",round(wall[c]/wall[1],3),"ms/position",round(wall[c]/(c%10),4))
    return profiles


def schedule(k,costs):
    """Shortest path over exact-length groups. Timing is learned offline."""
    require(type(k) is int and 1<=k<=63 and 1 in costs,"scheduler bounds")
    for code,cost in costs.items():
        require(type(code) is int and code in (1,*range(2,9),*range(12,19)) and
                np.isfinite(cost) and cost>0,"profile")
    best=[(0,[])]
    for n in range(1,k+1):
        best.append(min((best[n-c%10][0]+v,best[n-c%10][1]+[c])
                        for c,v in costs.items() if c%10<=n))
    return best[k][1]

def fixed(k,width,grid):
    plan=[]
    while k:
        n=min(width,k)
        plan.append(n+10 if grid and n>1 else n)
        k-=n
    return plan

def evaluate(root,profiles):
    for k,d in [(0,{1:2}),(64,{1:2}),(1,{12:1}),(3,{1:2,19:1}),(4,{1:np.nan}),(1,{1:-2})]:
        try:schedule(k,d)
        except ValueError:continue
        raise ValueError("unsafe schedule")
    require(schedule(6,{1:4,13:6,14:7})==[13,13] and schedule(3,{1:2})==[1]*3,"planner")
    print("PASS invalid profiles, non-greedy optimum and serial fallback")
    from tokenizers import Tokenizer
    tok=Tokenizer.from_file("models/qwen3/tokenizer.json")
    cases=[]
    for n,k,tail in [(17,8,"The three largest oceans by area are"),
                     (47,13,"A bakery opens at six and closes at noon. It is open for"),
                     (4089,23,"Write a Python function that merges two sorted lists.")]:
        suffix=tok.encode(tail).ids
        require(len(suffix)<n,"fixture")
        ids=prompt(n)
        ids[-len(suffix):]=suffix
        costs=profiles[min(profiles,key=lambda length:abs(length-n))]
        selected=schedule(k,costs)
        require(sum(c%10 for c in selected)==k,"coverage")
        plans={"serial":[1]*k,"prior4":fixed(k,4,False),"grid4":fixed(k,4,True),
               "grid8":fixed(k,8,True),"planned":selected}
        cases.append((ids,k,plans))
    snapshot()
    times=test(root,cases)
    for ids,k,plans in cases:
        n=len(ids)
        planned=np.array(times[n,"planned"])[:,0]
        for label in plans:
            wall,gpu=np.array(times[n,label]).T
            print("heldout",n,k,label,"wall GPU ms",round(median(wall),4),round(median(gpu),4),
                  "paired speedup from planning",round(median(wall/planned),3),
                  "wins",int((planned<wall).sum()),"/",len(wall))

if __name__=="__main__":
    snapshot()
    with tempfile.TemporaryDirectory(dir="build/ane") as temp:
        root=Path(temp).resolve()
        compile_curve(root)
        costs=profile(root)
        evaluate(root,costs)
    snapshot()
