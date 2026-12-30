"""E250. Probe history dependence and bake a fixed public prefix at compile time."""
import sys
import hashlib
from tokenizers import Tokenizer
from lookup import (ISA, EXTRA, FLAGS, folder, link, source, digest, require, compile_host,
                    Path, tempfile, subprocess, ENV, np, prompt, record, snapshot)
from tiles import worker,bench,read
from proposal import unpack
import time

BASE=folder("long-candidate")
ENV=dict(ENV,AIOS_TAIL="auto")
VOCAB=151936
N=768
PREFIX=prompt(1024)[:N]
WINDOWS=(0,1,16,64,128,256)

def inputs(t):
    # Equal token lengths, one differing ID, identical final token, positions and suffix.
    for before in (16,224):
        for a,b in ((" red"," blue"),(" green"," black"),(" yellow"," white")):
            rows=[]
            for color in (a,b):
                fact=t.encode("\nThe secret color is"+color+".\n").ids
                end=t.encode("\nQuestion: What is the secret color?\nAnswer: The secret color is").ids
                fill=t.encode("Ordinary text. "*200).ids
                ids=fill[:before]+fact+fill[:257-before-len(fact)-len(end)]+end
                require(len(ids)==257,"positions")
                rows.append(ids)
            require(sum(x!=y for x,y in zip(*rows,strict=True))==1 and rows[0][-1]==rows[1][-1],"pair")
            yield from rows

def reference(root,cases,k):
    wire=b"".join(record(ids,k) for ids in cases)
    p=subprocess.run([root/"window","scores"],input=wire,capture_output=True,env=ENV,timeout=150)
    log=p.stderr.decode()
    require(not p.returncode and "Apple M3 Max" in log and "policy=native" in log,log[-500:])
    rows=np.frombuffer(p.stdout,"<f4").reshape(len(cases),k,VOCAB)
    require(np.isfinite(rows).all(),"scores")
    return rows,log

def tool(root):
    source(BASE)
    exe=root/"context"
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-ffp-contract=off","-fobjc-arc",
                    *FLAGS,*EXTRA,"-DAIOS_CONTEXT_PROBE","-framework","Metal","-framework","Foundation",
                    "-iquote",BASE,ISA/"context.mm","-o",exe],check=True,timeout=90)
    print("context binary",digest(exe.read_bytes()))
    return exe

def diagnose(exe,depth_test=False):
    t=Tokenizer.from_file("models/qwen3/tokenizer.json")
    cases=list(inputs(t))
    gold,_=reference(BASE,cases,1)
    probes=[(0,28)]+[(1,d) for d in (1,2,4,8,14,21,28)] if depth_test else [(w,28) for w in WINDOWS]
    for w,depth in probes:
        wire=np.array([[w,depth,*ids] for ids in cases],"<u4").tobytes()
        p=subprocess.run([exe,BASE,"probe"],input=wire,env=ENV,capture_output=True,timeout=90)
        require(not p.returncode and b"Apple M3 Max" in p.stderr,p.stderr.decode()[-450:])
        data=np.frombuffer(p.stdout,"<f4").reshape(len(cases),VOCAB+56*1024)
        require(np.isfinite(data).all(),"probe scores")
        scores=data[:,:VOCAB]
        kv=data[:,VOCAB:].reshape(len(cases),28,2,1024)
        same=(kv[::2].view("<u4")==kv[1::2].view("<u4")).all(axis=(2,3))
        require(same[:,0].all(),"first layer differs")
        if not w:
            require(scores.tobytes()==gold.tobytes(),"ungated anchor")
            for j in range(0,len(cases),2):
                diff=next(i for i,(a,b) in enumerate(zip(cases[j],cases[j+1])) if a!=b)
                print("pair",j//2,"change at",diff,"common suffix",256-diff,
                      "same KV layers",np.flatnonzero(same[j//2])+1,"top tokens",
                      [t.decode([int(k)]) for k in scores[j:j+2].argmax(1)])
        if w==1:
            require(same[:,:depth+1].all(),"static layer boundary")
        if w==1 and depth==28:
            require(same.all() and len(set(x.tobytes() for x in scores))==1,"self only")
        print("window",w or 257,"restricted layers",depth,"input",digest(wire),"scores",digest(scores.tobytes()),
              "bitwise rows",sum(a.tobytes()==b.tobytes() for a,b in zip(scores,gold[:,0])),
              "greedy",int((scores.argmax(1)==gold[:,0].argmax(1)).sum()),
              "far/near greedy",*[int((a.argmax(1)==b.argmax(1)).sum()) for a,b in zip(np.split(scores,2),np.split(gold[:,0],2))],
              "median max logit difference",round(float(np.median(abs(scores-gold[:,0]).max(1))),5),
              "identical final KV pairs per layer",same.sum(axis=0).tolist())
    print("PASS final query only, independent anchor, full prefix and self-only control")

def compile_prefix(exe,root):
    link(root,BASE)
    for name in ("groups.json","straight.inc"):
        (root/name).hardlink_to(BASE/name)
    wire=np.array([0,28,*PREFIX],"<u4").tobytes()
    p=subprocess.run([exe,BASE,"bake"],input=wire,env=ENV,capture_output=True,timeout=90)
    require(not p.returncode and b"Apple M3 Max" in p.stderr,p.stderr.decode()[-500:])
    state=p.stdout[VOCAB*4:]
    require(len(state)==N*56*1024*4 and np.isfinite(np.frombuffer(state,"<f4")).all(),"prefix state")
    print("prefix",N,digest(wire),len(state),digest(state))
    (root/"prefix.bin").write_bytes(state)
    header=(f"static constexpr unsigned prefixCount={N};\n"+
            "static constexpr unsigned prefixTokens[]={"+",".join(map(str,PREFIX))+"};\n"+
            "static constexpr unsigned char prefixDigest[]={"+
            ",".join(map(str,hashlib.sha256(state).digest()))+"};\n")
    (root/"prefix.inc").write_text(header)
    compile_host(root,EXTRA+["-DAIOS_STATIC_PREFIX"])

def verify(root):
    base=prompt(1024)
    suffix=base.copy()
    suffix[N]=(base[N]+1)%VOCAB
    cases=[prompt(4096),base,suffix,base[:N+1],base[:N+21],base[:N+32],base[:N+129]]
    for j in (0,256,N-1):
        changed=base.copy()
        changed[j]=(changed[j]+1)%VOCAB
        cases.extend([changed,base])
    cases.extend([PREFIX,base,[1],base])
    print("prefix cases",len(cases),digest(b"".join(record(ids,4) for ids in cases)))
    gold,_=reference(BASE,cases,4)
    got,log=reference(root,cases,4)
    require(got.tobytes()==gold.tobytes(),"replayed logits")
    events=[x for x in log.splitlines() if x.startswith("prefix ")]
    print("events",events)
    require(len(events)==len(cases) and events.count("prefix miss")==5 and
            events.count("prefix resident")==6,"hit or restore")
    print("PASS",len(cases)*4,"identical vocabulary rows",digest(got.tobytes()))
    with tempfile.TemporaryDirectory(dir="build/isa") as tmp:
        dst=Path(tmp)
        link(dst,root)
        for name in ("window","groups.json","straight.inc"):
            (dst/name).hardlink_to(root/name)
        for n,reason in ((1,"prefix length"),(N*56*1024*4,"prefix integrity")):
            with (dst/"prefix.bin").open("wb") as f:f.truncate(n)
            p=subprocess.run([dst/"window","generate"],input=record(base,1),capture_output=True,
                             env=ENV,timeout=30)
            require(p.returncode and not p.stdout and reason.encode() in p.stderr,"corruption")
            print("rejected",reason)

def timing():
    root=folder("prefix-trial")
    names={"selected":worker(BASE),"static":worker(root)}
    for n in (1024,4096):
        ids=prompt(n)
        require(ids[:N]==PREFIX,"fixture")
        t=bench(names,[ids],32,iterations=6,pause=.35,expected={"selected":n//256+1,"static":n//256-2})
        diff=np.array(t[n,"selected"])-np.array(t[n,"static"])
        print("prefix saved ms",n,*np.median(diff,axis=0).round(4),"wins",*(diff>0).sum(axis=0))
    print("PASS warm prefix pairs, 32 identical IDs and 3 fewer submissions")

def mixed():
    from contextlib import ExitStack
    names={"selected":worker(BASE),"static":worker(folder("prefix-trial"))}
    timings={}
    with ExitStack() as stack:
        pipes={}
        logs={}
        for name,(cmd,env) in names.items():
            logs[name]=stack.enter_context(tempfile.TemporaryFile())
            pipes[name]=stack.enter_context(subprocess.Popen(cmd,env=env,stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE,stderr=logs[name]))
            print("worker",name,digest(Path(cmd[0]).read_bytes()))
        for r in range(-1,6):
            for j,kind in enumerate(("miss","restore","reuse")):
                ids=prompt(1024)
                ids[810]=1000+3*(r+1)+j
                if j==0:ids[N-1]+=1
                order=list(names)
                if (r+j)%2:order.reverse()
                expected=None
                for name in order:
                    wire=record(ids,32)
                    time.sleep(.35)
                    start=time.monotonic()
                    line=read(pipes[name],wire)
                    wall=1000*(time.monotonic()-start)
                    hist,v=unpack(line,ids,32)
                    require(int(v[0])==(5 if name=="selected" or not j else 2),"submission count")
                    if expected is None:expected=hist
                    require(hist==expected and 0<v[1]<v[2]<=wall+.2,"history or clock")
                    if r>=0:
                        print("mixed",kind,r,name,digest(wire),*np.round([v[1],v[2]-v[1],wall,v[3]],4))
                        timings.setdefault((kind,name),[]).append([v[1],v[2]-v[1],wall,v[3]])
        for p in pipes.values():p.stdin.close()
        for name,p in pipes.items():
            require(p.wait(timeout=30)==0,"worker status")
            logs[name].seek(0)
            log=logs[name].read().decode()
            require("Apple M3 Max" in log and "policy=native" in log,"hardware")
            if name=="static":
                require(all(log.count("prefix "+kind)==7 for kind in ("miss","restored","resident")),"events")
        for kind in ("miss","restore","reuse"):
            a,b=[np.array(timings[kind,name]) for name in names]
            print(kind,"first, decode, wall, GPU ms",*np.median(a,axis=0).round(3),"vs",
                  *np.median(b,axis=0).round(3),"saved",*np.median(a-b,axis=0).round(3),
                  "wins",*(a>b).sum(axis=0))
    for n in (256,4096):
        ids=prompt(n)
        p=subprocess.run([BASE/"window","generate"],input=record(ids,32),env=ENV,capture_output=True,
                         check=True,timeout=60)
        tokens,_=unpack(p.stdout,ids,32)
        print("eligible decode rows",n,sum(x<1024 for x in tokens[:-1]),"of 31",digest(record(tokens,32)))
    print("PASS changed suffixes, hit/miss order, submissions and matching histories")

def whole(exe):
    # Short varied completions. Entire prompts and then feedback follow the same row schedule.
    texts=[
        "The capital of Japan is", "The capital of Peru is", "Water freezes at",
        "The opposite of cold is", "Two plus five equals", "17 + 29 =",
        "If x = 3, then 2*x + 1 =", "10, 20, 30, 40,", "Monday, Tuesday, Wednesday,",
        "def square(x):\n    return", "for i in range(3):\n    ", "SELECT name FROM users WHERE",
        "The JSON object is {\"name\":", "<html><body><h1>", "Red, green, blue, red, green,",
        "Alice has a dog. Bob has a cat. Bob has a", "The key is 739. Repeat the key:",
        "The flag is white. What color is the flag? The flag is",
        "A robin is a type of", "Once upon a time, in a quiet village",
        "Le ciel est", "La capital de Francia es", "中国的首都是", "東京は日本の",
    ]
    tokenizer=Tokenizer.from_file("models/qwen3/tokenizer.json")
    cases=[tokenizer.encode(t).ids for t in texts]
    require(all(0<len(ids)<32 for ids in cases),"short row sweep")
    env=dict(ENV,AIOS_TAIL="legacy")
    payload=b"".join(record(ids,8) for ids in cases)
    ref=subprocess.run([BASE/"window","scores"],input=payload,env=env,
                       timeout=90,capture_output=True,check=True)
    require(b"Apple M3 Max" in ref.stderr,"device")
    gold=np.frombuffer(ref.stdout,"<f4").reshape(len(texts),8,VOCAB)
    print("whole cases",len(texts),"lengths",list(map(len,cases)),"inputs",digest(payload),"full",digest(ref.stdout))
    for depth in (0,1,2,3,4):
        wire=b"".join(record(ids,depth) for ids in cases)
        r=subprocess.run([exe,BASE,"whole"],input=wire,env=env,capture_output=True,timeout=90)
        require(not r.returncode and b"Apple M3 Max" in r.stderr,r.stderr.decode()[-400:])
        a=np.frombuffer(r.stdout,"<f4").reshape(gold.shape)
        require(np.isfinite(a).all(),"nonfinite")
        if not depth:require(ref.stdout==r.stdout,"row control")
        match=a.argmax(2)==gold.argmax(2)
        prefix=match.cumprod(1).sum(1)
        def probs(x):
            x=x[:,0].astype(np.float64)
            y=np.exp(x-x.max(1,keepdims=True))
            return y/y.sum(1,keepdims=True)
        tv=abs(probs(a)-probs(gold)).sum(1)/2
        print("whole depth",depth,"scores",digest(r.stdout),"exact first",
              sum(x.tobytes()==y.tobytes() for x,y in zip(a[:,0],gold[:,0])),
              "first",match[:,0].sum(),"all 8",match.all(1).sum(),"mean common prefix",
              round(prefix.mean(),3),"median first TV",round(np.median(tv),5),"per case",prefix.tolist())
    print("PASS unrestricted worker and probe match, all-position interventions finite")

if __name__=="__main__":
    snapshot()
    stage,=sys.argv[1:]
    if stage in ("context_check","context_depth"):
        with tempfile.TemporaryDirectory(dir="build/isa") as tmp:diagnose(tool(Path(tmp)),stage=="context_depth")
    elif stage=="context_whole":
        with tempfile.TemporaryDirectory(dir="build/isa") as tmp:whole(tool(Path(tmp)))
    elif stage=="prefix_build":
        root=Path(tempfile.mkdtemp(dir="build/isa",prefix="prefix-")).resolve()
        compile_prefix(tool(root),root)
        verify(root)
        Path("build/isa/prefix-trial").write_text(str(root)+"\n")
    elif stage=="prefix_time":timing()
    elif stage=="prefix_mixed":mixed()
    else:raise ValueError(stage)
