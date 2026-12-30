"""E204/205. Validate the graph cut, emit a partition and test a single substitution."""
import json
from copy import deepcopy
from pipeline import (BASE,ENV,Path,np,linked,weights,fp,stage,invoke,compile_probe,require,
                      tempfile,snapshot,prompt,digest,subprocess)
from test_window import record
from tokenizers import Tokenizer

def regions(actions,calls,slots,source):
    def live(addr,j,size,fmt):
        matches=[s for s in slots if s["offset"]==addr and
                 ("first" not in s or s["first"]<j<=s["last"])]
        require(len(matches)==1,"ambiguous storage")
        s=matches[0]
        require(s["bytes"]==size and s["storage"]==fmt and not s.get("persistent"),"layout")
        return s
    def op(i,expr):
        return any(line.startswith(f"kernel void k{calls[i][0]}(") and line.endswith(expr+"}")
                   for line in source.splitlines())
    found=[]
    for j,(kind,h,d) in enumerate(actions[:-4]):
        if kind!=5 or actions[j+1]!=actions[j]:continue
        if not op(j+2,"float x=a[i];o[i]=(x/(1.0f+exp(-x)))*b[i];"):continue
        gate,up,act,down,add=calls[j:j+5]
        require(actions[j+2:j+5]==[(0,0,0),(5,d,h),(0,0,0)] and
                op(j+4,"float x=a[i];float y=b[i];o[i]=x+y;"),"operators")
        require(gate[4]==up[4] and act[4:6]==(gate[8],up[8]) and down[4]==act[8]
                and add[5]==down[8] and add[4]!=add[5],"consumer")
        rows=gate[1]//h
        require(rows==256 and d%32==h%32==0 and all(c[1:3]==(rows*m,2) for c,m in
                zip((gate,up,act,down,add),(h,h,h,d,d))),"shape")
        x=live(gate[4],j,4*rows*d,"float32")
        require(x.get("last")==j+1,"source")
        for i in (j,j+1,j+3):
            require("first" not in live(calls[i][5],i,2*h*d,"bf16"),"constant")
        for i,last,m in ((j,j+2,h),(j+1,j+2,h),(j+2,j+3,h),(j+3,j+4,d)):
            out=live(calls[i][8],last,4*rows*m,"float32")
            require(out.get("first")==i and out["last"]==last,"lifetime")
            for s in slots:
                if s is out or s.get("last",-1)<i or s.get("first",0)>last:continue
                require(out["offset"]+out["bytes"]<=s["offset"] or
                        s["offset"]+s["bytes"]<=out["offset"],"alias")
        found.append(dict(start=j,hidden=h,width=d,rows=rows,weights=[c[5] for c in (gate,up,down)]))
    require(found,"no cut")
    return found

def plan(region,indices):
    h=region["hidden"]
    ids=sorted(map(int,indices))
    require(len(ids)==len(set(ids)) and 0<len(ids)<h and len(ids)%32==0 and
            ids[0]>=0 and ids[-1]<h,"partition")
    return dict(region=region,ane=ids,metal=sorted(set(range(h))-set(ids)),
                slots=2,dependencies=["pack","signal 1","partial","wait 2","merge"])

def eligible(errors,matches,paired):
    return (len(errors)==len(matches)==3 and all(0<=e<1e-4 for e in errors)
            and all(t==8 for t in matches) and len(paired)==9 and np.isfinite(paired).all()
            and np.median(paired)>0 and sum(x>0 for x in paired)>=7)

def inspect():
    folder=Path("build/capture/e122")
    source=(BASE/"prefill.inc").read_text()
    require(source==(folder/"prefill.inc").read_text(),"paired allocation")
    args=(*linked(BASE,True),json.loads((folder/"prefill-memory.json").read_text())["slots"],source)
    cuts=regions(*args)
    require(len(cuts)==28 and cuts[0]["start"]==29 and cuts[0]["width"]==1024 and
            cuts[0]["hidden"]==3072,"probe specialization")
    print("regions",len(cuts),"first",cuts[0])
    for key in ("state","shape","duplicate","alias","lifetime","layout","operator"):
        a,c,s,src=deepcopy(args)
        out=next(t for t in s if t.get("first")==29)
        if key=="state":a[31]=(1,0,0)
        if key=="shape":a[32]=(5,1024,512)
        if key=="lifetime":out["last"]+=1
        if key=="layout":out["storage"]="int64"
        if key=="alias":s.append(dict(out,offset=out["offset"]+4))
        if key=="operator":src=src.replace("exp(-x)","exp(x)")
        try:
            if key=="duplicate":plan(cuts[0],[1]*256)
            else:regions(a,c,s,src)
        except ValueError:continue
        raise ValueError("admitted "+key)
    require(eligible([0]*3,[8]*3,[1]*9) and not any(eligible(*args) for args in (
        ([1e-4]*3,[8]*3,[1]*9),([0]*3,[8]*3,[]),([0]*3,[8]*3,[-1]*9),
        ([0]*3,[7]*3,[1]*9))),"admission")
    print("PASS seven invalid cuts and admission controls")
    return cuts[0]

def run(root,cut,width):
    compile_probe(root,width)
    raw=weights()
    def prefix(ids):
        invoke(root,"metal",np.asarray(ids,"<i8").tobytes())
        return np.fromfile(root/"x.bin","<f4").reshape(256,1024)
    x=prefix(prompt(4096)[:256])
    g,u,d=map(fp,raw)
    gate=x@g.T
    importance=np.linalg.norm(gate/(1+np.exp(-gate))*(x@u.T),axis=0)*np.linalg.norm(d,axis=0)
    require(np.isfinite(importance).all(),"activation")
    options=dict(low=importance.argsort()[:width],first=np.arange(width),
                 random=np.random.default_rng(204).permutation(len(g))[:width])
    tok=Tokenizer.from_file("models/qwen3/tokenizer.json")
    texts=[("Calculate the balance. ","Account {} pays 17 dollars, then receives 9 dollars.\n"),
           ("A lighthouse keeper's diary.\n","Day {}. The air was cold and the waves broke across the rocks.\n"),
           ("# Update inventory\n","box[{}] = max(0, old - reserved) + deliveries\n")]
    panels=[]
    for title,line in texts:
        ids=tok.encode(title+"".join(line.format(i) for i in range(50))).ids[:256]
        require(len(ids)==256,"panel")
        data=record(ids,8)
        prefix(ids)
        saved=[(root/file).read_bytes() for file in ("x.bin","metal.bin")]
        (root/"combined.bin").write_bytes(saved[1])
        ref=subprocess.run([BASE/"window","scores"],env=ENV,input=data,capture_output=True,timeout=90,check=True).stdout
        require(invoke(root,"scores",data)==ref*2,"identity substitution")
        panels.append((data,saved,ref))
        print("identity control",digest(data),digest(ref))
    for name,idx in options.items():
        p=plan(cut,idx)
        blob=json.dumps(p,sort_keys=True).encode()
        Path(f"build/ane/partition-{width}-{name}.json").write_bytes(blob)
        print(width,name,digest(blob),"contribution share",importance[idx].sum()/importance.sum())
        stage(root,raw,np.array(p["ane"]))
        errors,matches,paired=[],[],[]
        for i,(data,(x,y),ref) in enumerate(panels):
            (root/"x.bin").write_bytes(x)
            (root/"metal.bin").write_bytes(y)
            measure=i==0
            log=invoke(root,"shared",**({} if measure else {"AIOS_SERIAL_ONLY":"1"})).decode()
            if measure:
                times=np.array([list(map(float,l.split()[1:])) for l in log.splitlines() if l.startswith("pipeline ")])
                require("event pipeline PASS" in log and times.shape==(27,4),"timing")
                paired=(times[times[:,1]==0,2]-times[times[:,1]==p["slots"],2])/6
                print("paired ms per block",*paired,"wins",sum(paired>0))
            a,b=np.frombuffer(invoke(root,"scores",data),"<f4").reshape(2,8,151936)
            require(a.tobytes()==ref and np.isfinite(b).all() and b.tobytes()!=ref,"intervention")
            errors.append(float(max(np.linalg.norm(b.astype("f8")-a,axis=1)/np.linalg.norm(a.astype("f8"),axis=1))))
            matches.append(int((a.argmax(1)==b.argmax(1)).sum()))
        print(width,name,"max row errors",errors,"ids",matches,"eligible for further test",eligible(errors,matches,paired))

if __name__=="__main__":
    require(ENV.get("WITH_ANE")=="1","opt in")
    snapshot()
    cut=inspect()
    for width in (1024,256):
        with tempfile.TemporaryDirectory(dir="build/ane") as tmp:run(Path(tmp).resolve(),cut,width)
    snapshot()
