"""E288+. Compiler contracts and execution checks for two different causal graphs."""
from pathlib import Path
import hashlib
import sys
import numpy as np
from binding import capture,bind
from test_graph import CASES
from ir import check

def inputs():
    for name,tile in (("quantized",64),("decoder",256)):
        source,task=CASES[name]
        seen=0
        for row in Path(__file__).with_name("SHA256SUMS").read_text().splitlines():
            sha,f=row.split()
            if Path(f)==source or Path(f).parent==source:
                with open(f,"rb") as stream:
                    check(hashlib.file_digest(stream,"sha256").hexdigest()==sha,"fixture "+f)
                print(f,sha)
                seen+=1
        check(seen,"unverified input")
        yield name,source,task,tile


def plan():
    from test_window_plan import fixture
    from test_memory import reject
    from window_plan import pattern
    for name,source,task,tile in inputs():
        a,b,cap=capture(source,task,tile)
        result=bind(a,b,cap,source)
        check(result["paired"]==(name=="decoder"),"expected lowering")
        print(name,"bindings",result["links"])
        for graph in (a,b):
            width=graph.inputs["position"].count
            from optimize import fuse
            g=fuse(graph)
            i=next(j for j,c in enumerate(g.calls) if c[0]=="index_copy")
            value=g.calls[i+1][2]
            g.emit("extra",[value],value.shape,"")
            reject(lambda:pattern(g,width))
            g=fuse(graph)
            c=next(c for c in g.calls if c[0]=="softmax")
            g.attrs[c[2].slot]["axis"]=2
            reject(lambda:pattern(g,width))
    g,kt,_,_=fixture()
    check(pattern(g,1)==(6,2,32),"alternate GQA shape")
    g.attrs[kt.slot]["axes"]=(0,2,1,3)
    reject(lambda:pattern(g,1))
    print("PASS MHA, GQA, cache consumers, softmax axis and transpose")


def build():
    import tempfile
    import subprocess
    from binding import compile_image
    from test_window import record
    parent=Path(tempfile.mkdtemp(prefix="bound-",dir="build/isa")).resolve()
    for name,source,task,tile in inputs():
        root=parent/name
        compile_image(source,task,tile,root)
        samples=[list(range(n)) for n in (tile,1,33,tile)]
        wire=b"".join(record(ids,3) for ids in samples)
        data=subprocess.check_output([root/"window","generate"],input=wire,timeout=100)
        rows=[line.split()[7:] for line in data.splitlines()]
        check(len(rows)==4 and all(len(row)==3 for row in rows) and rows[0]==rows[-1],"generated lengths")
        print(name,"IDs",rows)
    Path("build/isa/bound").write_text(str(parent)+"\n")
    print("PASS independent builds, strict pipeline loading and repeated requests")


def deployment(name):
    import json
    root=Path(Path("build/isa/bound").read_text().strip())/name
    meta=json.loads((root/"manifest.json").read_text())
    info=meta["binding"]
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    check(digest(root/"window")==info["worker"],"worker drift")
    expected=info["archives"].copy()
    for prefix,obj in (("op",meta),("prefill",meta["prefill"])):
        expected.update({prefix+str(i):sha for i,sha in enumerate(obj["archives"])})
    check({p.stem:digest(p) for p in root.glob("*.archive")}==expected,"archive drift")
    print(name,info["worker"],len(expected),"archives",meta["weights_sha256"])
    return root,meta


def run(root,mode,wire):
    import subprocess
    p=subprocess.run([root/"window",mode],input=wire,capture_output=True,timeout=240)
    check(p.returncode==0 and b"GPU Apple M3 Max" in p.stderr,p.stderr.decode()[-400:])
    return p.stdout


def oracle():
    import torch
    from capture import load
    from test_window import record
    import subprocess
    torch.set_num_threads(3)
    rng=np.random.default_rng(290)
    for name,source,task,tile in inputs():
        root,meta=deployment(name)
        info=meta["binding"]
        model=load(source,task)
        vocab=model.config.vocab_size
        cases=[(rng.integers(1,vocab,n).tolist(),k) for n,k in
               [(tile+1,5),(1,4),(31,3),(32,3),(tile-1,4),(tile,4),(tile+32,3),(2*tile,1)]]
        cases.append(cases[0])
        wire=b"".join(record(ids,k) for ids,k in cases)
        print(name,"cases",[(len(p),k) for p,k in cases],hashlib.sha256(wire).hexdigest())
        scores=np.frombuffer(run(root,"scores",wire),"<f4").reshape(-1,vocab)
        generated=run(root,"generate",wire).splitlines()
        state=np.frombuffer(run(root,"state",wire),"<f4")
        check(np.isfinite(scores).all() and np.isfinite(state).all(),"finite")
        print("scores",hashlib.sha256(scores).hexdigest(),"cache",hashlib.sha256(state).hexdigest())
        i=j=0
        stops=[]
        for (ids,k),line in zip(cases,generated,strict=True):
            n=len(ids)
            y=list(map(int,line.split()[7:]))
            got=scores[i:i+k]
            i+=k
            check(len(y)==k and got.argmax(1).tolist()==y,"GPU feedback")
            with torch.no_grad():
                ref=model(input_ids=torch.tensor([ids+y[:-1]]),use_cache=True,logits_to_keep=k)
                logits=ref.logits[0].numpy()
                cache=np.stack([x[0].numpy() for pair in ref.past_key_values.to_legacy_cache() for x in pair])
            active=state[j:j+cache.size].reshape(cache.shape)
            j+=cache.size
            error=lambda a,b:np.linalg.norm(a-b,axis=1)/np.maximum(np.linalg.norm(b,axis=1),1e-20)
            rel=error(got,logits).max()
            drift=error(active.reshape(len(cache),-1),cache.reshape(len(cache),-1)).max()
            print(name,n,k,"max score and per-tensor KV relative L2",float(rel),float(drift),
                  "greedy",sum(logits.argmax(1)==y))
            check(rel<1e-4 and drift<1e-4 and logits.argmax(1).tolist()==y,"reference mismatch")
            for stop in (y[0],y[k//2],y[-1]):
                stops.append((np.array([n,k,stop,*ids],"<u4").tobytes(),y[:y.index(stop)+1]))
        check(i==len(scores) and j==len(state) and np.array_equal(scores[:5],scores[-5:]),"coverage")
        replies=run(root,"eos",b"".join(x for x,_ in stops)).splitlines()
        for line,(_,want) in zip(replies,stops,strict=True):
            check(int(line.split()[1])==len(want) and list(map(int,line.split()[7:]))==want,"EOS")
        for mode,data,why in (("generate",[0,1],"bounds"),("generate",[info["capacity"],2],"bounds"),
                              ("eos",[1,2,vocab,0],"bounds"),("generate",[2,1,1],"short prompt"),
                              ("generate",[1,1,vocab],"token range"),("generate",[1,65,0],"bounds")):
            p=subprocess.run([root/"window",mode],input=np.array(data,"<u4").tobytes(),
                             timeout=15,capture_output=True)
            check(p.returncode==1 and why.encode() in p.stderr and not p.stdout,"guard")
        print("PASS",name,i,"rows",j,"KV floats",len(stops),"EOS cases, repeat and six guards")
        del model
    long_check()


def long_check():
    import os,re,subprocess,tempfile
    from test_window import record,prompt
    root,_=deployment("decoder")
    control=Path(Path("build/isa/cached-window").read_text().strip())/"control"
    for n,k in ((513,8),(4096,32)):
        wire=record(prompt(n),k)
        ref=subprocess.run([control/"window","scores"],input=wire,env=dict(os.environ,AIOS_CHECK_CACHE="1"),
                           capture_output=True,check=True,timeout=180)
        hashes=re.findall(rb"active_kv (\d+) (\d+) ([a-f0-9]{64})",ref.stderr)
        check(len(hashes)==2,"control KV")
        a,b=[np.frombuffer(s,"<f4").reshape(k,151936) for s in (ref.stdout,run(root,"scores",wire))]
        seq=list(map(int,run(root,"generate",wire).split()[7:]))
        print("control",n,k,"byte equality",np.array_equal(a,b),"max abs",float(np.max(np.abs(a-b))),
              "scores",hashlib.sha256(b).hexdigest())
        check(a.tobytes()==b.tobytes() and a.argmax(1).tolist()==seq,"linked worker score drift")
        for count,(cursor,size,sha) in zip((1,k),hashes,strict=True):
            with tempfile.TemporaryFile(dir="build/isa") as f:
                subprocess.run([root/"window","state"],input=record(prompt(n),count),stdout=f,timeout=180,check=True)
                check(f.tell()==int(size) and int(cursor)==n+count-1,"state size")
                f.seek(0)
                actual=hashlib.file_digest(f,"sha256").hexdigest()
                print("active",cursor.decode(),size.decode(),actual)
                check(actual==sha.decode(),"linked worker cache drift")
    print("PASS full vocabulary and active state against linked control")


def timing():
    import subprocess,os
    from test_cached_window import images,BASE
    from grouped import prompt
    from tiles import worker,bench
    from gap_graph import fingerprint,command
    root,_=deployment("decoder")
    _,direct=images()
    fingerprint()
    subprocess.run(["llama-cli","--version"],check=True)
    names={"selected":worker(BASE),"direct":worker(direct),
           "bound":([root/"window","generate"],dict(os.environ)),"llama":command("default")}
    check(all("AIOS_CHECK_CACHE" not in env for _,env in names.values()),"diagnostics")
    ns=(4096,512,64)
    t=bench(names,[prompt(n) for n in ns],32,iterations=6,pause=.15)
    for n in ns:
        x=np.array(t[n,"bound"])[:,:3]
        for key in names:
            if key=="bound":continue
            y=np.array(t[n,key])[:,:3]
            print(n,"bound vs",key,"first decode wall ratio",*np.median(x/y,axis=0).round(4),
                  "saved ms",*np.median(y-x,axis=0).round(3),"wins",*(x<y).sum(axis=0))
    print("PASS verified resident comparison, reversed pairs, fixed histories")


if __name__=="__main__":{"binding_plan":plan,"binding_build":build,"binding_check":oracle,"binding_time":timing}[sys.argv[1]]()
