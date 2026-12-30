"""Offline checks for real-position replays and the paired 512-row panel."""
from statistics import mean, median
from math import isfinite
import sys
from wide_review import read, require, show

fixture = "7eee498a35906b5b240de7bd7b2472d9e7ba8ebbc23da058e1f8e4f6b8880db0"
logits = "da46e010201fcbc4176d954988b48e2e28c75b51a18831a2320a9de08c6d0ee3"
active = "ef11e75db0223274311541d7b1d3f692d8a7dbcc3e63c64b910e6611d6c5ea45"


def difference(label, a, b):
    d = [x-y for x,y in zip(a,b,strict=True)]
    show(label, "means", mean(a), mean(b), "delta", mean(d), "median", median(d),
         "range", min(d), max(d), "positive", sum(x>0 for x in d))


def balanced(order, expected):
    for j, group in enumerate(order):
        require(len(group)==len(expected) and set(group)==expected, "case coverage")
        if j%2:
            require(group==order[j-1][::-1], "reversed order")


def replay(path):
    rows = read(path)
    require(sum(p[:2]==["PASS","captured"] and p[-3:]==["CPU-checked","KV","reads"] for p in rows)==3, "replay checks")
    cases = {("shared",x) for x in [1,2,4,7,14,28]}
    cases.update((m,b) for m in ("private","segment","merge","read") for b in (1,28))
    for n in (512,2048,4096):
        span = n+31
        size = span*28*2*8*128*4
        partial = ((span+15)//16)*28*16*130*4
        exact, = [p for p in rows if p[:2]==["exact",str(n)]]
        require(int(exact[-2])==size, "active size")
        tokens, = [p[2:] for p in rows if p[:2]==["greedy",str(n)]]
        require(len(tokens)==32 and all(0<=int(t)<151936 for t in tokens),"greedy")
        if n==4096:
            require((exact[3],exact[5],exact[-1])==(fixture,logits,active), "E306 identity")
        geometry, = [p for p in rows if p[:2]==["geometry",str(span)]]
        require(list(map(int,geometry[3::2]))==[28,size,partial,4], "geometry")
        order = [[] for _ in range(12)]
        times = {c:[] for c in cases}
        for p in rows:
            if p[:2]!=["replay",str(span)] or p[2]=="-1":
                continue
            j, key, ms = int(p[2]), (p[3],int(p[4])), float(p[5])
            require(0<=j<12 and len(times[key])==j and isfinite(ms) and ms>0, "replay row")
            times[key].append(ms)
            order[j].append(key)
        balanced(order,cases)
        show("positions",span,"FP32 bytes per layer",size//28,"partials per layer",partial//28)
        show("shared means ms, blocks 1 2 4 7 14 28",*(mean(times["shared",b]) for b in (1,2,4,7,14,28)))
        for m in ("shared","private","segment","merge","read"):
            difference(m+" distant minus immediate",times[m,28],times[m,1])
        def reuse(m):
            return [a-b for a,b in zip(times[m,28],times[m,1],strict=True)]
        difference("reuse saving shared vs read",reuse("shared"),reuse("read"))
        difference("shared minus read",times["shared",28],times["read",28])
        difference("segment minus read",times["segment",28],times["read",28])
        show("effective KV GB/s read and shared",*(size/mean(times[m,28])/1e6 for m in ("read","shared")))
        difference("distinct minus shared",times["private",28],times["shared",28])
    return tokens


def panel(path, n):
    rows = read(path)
    workers = ("wide","llama","am","lm","aa","la")
    require([p[1:] for p in rows if p[0]=="fixture"]==[[fixture,"rounds",str(n)]],"fixture")
    history, = [p[1:] for p in rows if p[0]=="greedy"]
    require(len(history)==32 and any(p[:2]==["PASS","matched"] for p in rows),"generation")
    if n==8:
        modes = ["stock","full","attention"]
        require([p[1:] for p in rows if p[0]=="state"]==[[m,"946634752",active] for m in modes],"KV")
        for e,k in (("mixed",32),("default",2)):
            scores = [p[2:] for p in rows if p[:2]==["logits",e]]
            sha = logits if e=="mixed" else scores[0][-1]
            require(scores==[[m,str(k),sha] for m in modes],"logits")
    identities = [(p[0],p[1],p[2] if p[0]=="worker" else "") for p in rows
                  if p[0] in ("worker","libpair.dylib","libggml-metal.so")]
    require([p[1] for p in identities if p[0]=="worker"]==list(workers) and len(identities)==8,"workers")
    binaries = {w:sha for kind,w,sha in identities if kind=="worker"}
    require(binaries["am"]==binaries["aa"] and binaries["lm"]==binaries["la"]
            and len(set(binaries.values()))==4,"profiled binaries")
    trial, profile, state, active_pct = {}, {}, {}, {}
    order = [[] for _ in range(n)]
    for p in rows:
        if p[0] not in ("trial","profile","residency","operating") or p[1]=="-1":
            continue
        j,w = int(p[1]),p[2]
        key = (j,w)
        require(0<=j<n and w in workers, "sample")
        if p[0]=="trial":
            first,dt,wall,fg,dg = map(float,p[3:8])
            require(key not in trial and 0<first<1550 and 0<dt<410 and first+dt<=wall+.2 and isfinite(wall),"timing")
            trial[key] = first,dt,wall,fg,dg
            order[j].append(w)
        elif p[0]=="profile":
            f,cmd = map(int,p[3:5])
            total = float(p[5])
            counts = list(map(int,p[6::2]))
            groups = list(map(float,p[7::2]))
            native = w in ("am","aa")
            require(w in workers[2:] and f in (0,1) and (key,f) not in profile,"scope")
            require(cmd==((8,1) if native else (32,124))[f],"submissions")
            expected = {"am":[[1324,217,224,1549],[169,28,28,170]],
                        "lm":[[912,224,448,1136],[114,28,56,142]],
                        "aa":[[0,217,0,225],[0,28,0,29]],
                        "la":[[0,224,0,256],[0,28,0,32]]}
            skipped = ((1,2) if native else (120,)) if f else (0,)
            require(counts[:4]==expected[w][f] and counts[4] in skipped,"group counts")
            require(0<total<=trial[key][f]+.2 and .9*total<=sum(groups)<=1.02*total and
                    all((v>0 if c else v==0) for c,v in zip(counts,groups,strict=True)),"stage times")
            if native:
                require(abs(total-trial[key][3+f])<.01,"worker GPU agreement")
            profile[key,f] = groups+[total]
        elif p[0]=="residency":
            shares = {int(k):float(v) for k,v in (x.split("=") for x in p[6:])}
            require((key,p[3]) not in state and abs(sum(shares.values())+float(p[5])-100)<.01,"residency")
            state[key,p[3]] = shares.get(3,0)
        else:
            require(key not in active_pct and .98<=float(p[5])<=1 and 0<float(p[3])<=trial[key][2]+2,"coverage")
            active_pct[key] = float(p[5])
    balanced(order,set(workers))
    require(len(profile)==8*n,"coverage")
    if n==4:
        spread, = [float(p[-1]) for p in rows if p[:2]==["end","alignment"]]
        require(0<=spread<2 and set(active_pct)==set(trial) and len(state)==2*len(trial),"alignment")
    def values(w,i):
        return [trial[j,w][i] for j in range(n)]
    show("rounds",n,"mean first, decode, wall ms and decode tok/s")
    for w in workers:
        show(w,*(mean(values(w,i)) for i in range(3)),mean(31000/x for x in values(w,1)))
        if n==4:
            show("state 3 first and decode %",*(mean(state[(j,w),k] for j in range(n)) for k in ("first","decode")))
    for i,label in enumerate(("first","decode","wall")):
        difference(label,values("wide",i),values("llama",i))
    for w,b in zip(workers[2:],workers[:2]*2):
        show(w,"median meter change % first and decode",
             *(100*median(a/c-1 for a,c in zip(values(w,i),values(b,i))) for i in range(2)))
    for f in (0,1):
        for a,b in (("am","lm"),("aa","la")):
            for i,label in enumerate(("projection","attention","KV write","rest","unsampled","GPU")):
                if i==4 or (a=="aa" and i!=1):
                    continue
                def stages(w):
                    return [profile[(j,w),f][i] for j in range(n)]
                difference(f"{a} phase {f} {label}",stages(a),stages(b))
    # Each selected position consumes the input plus all tokens fed so far.
    positions = mean(4097+(j*7+3)%31 for j in range(n))
    logical = positions*28*2*8*128*4
    native,external = (mean(profile[(j,w),1][1] for j in range(n)) for w in ("aa","la"))
    show("mean active positions",positions,"FP32 logical bytes",logical,
         "effective GB/s native, external FP16, required at FP32 for external time",
         logical/native/1e6,logical/external/2e6,logical/external/1e6)
    return history, identities


if __name__=="__main__":
    prefix = sys.argv[1] if len(sys.argv)>1 else "results/2026-12-25-"
    tokens = replay(prefix+"e309-310-replay.txt")
    stock = panel(prefix+"e311-time.txt",8)
    traced = panel(prefix+"e311-states.txt",4)
    require(stock==traced and stock[0]==tokens,"changed histories or workers")
    print("PASS replay, scores, active cache, timing, stage coverage, worker identities and states")
