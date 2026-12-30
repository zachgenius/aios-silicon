"""E145. Independent inputs, reference drift, graph ordering and failure paths."""
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from check_resident import run
from paired import check,import_graph,pack,verify_source,reference
from resident import compile_resident


def reject(exe,mode,data,reason,expected=b""):
    p=subprocess.run([exe,mode],input=data,capture_output=True,timeout=60)
    check(p.returncode==1 and reason in p.stderr and p.stdout==expected,"rejection "+str(reason))


def test():
    source=Path("models/graphs/text")
    for f in ("config.json","model.safetensors"):
        verify_source(source/f)
    rng=np.random.default_rng(145)
    ids=np.concatenate([np.array([[0]*5,[1123]*5,[0,1123,1,1122,2],[42]*5]),
                        rng.integers(0,1124,(28,5))])
    print("fresh IDs",ids.tolist())
    samples=[dict(input_ids=x[None].astype("<i8")) for x in ids]
    g,model=import_graph(source,samples[0],"auto")
    exe,control,waits=compile_resident(g)
    target=np.stack([np.concatenate([a.ravel() for a in row]) for row in reference(model,source,samples)])
    messages=[pack(g,s) for s in samples]
    payload=b"".join(messages)
    baseline,_=run(control,payload,"--reuse")
    check(waits["F"]==1 and waits["R"]==41 and waits["E"]<27,"schedule")
    results={}
    for key in "MEF":
        raw,rows=run(exe,payload,key)
        check(len(rows)==len(samples) and all(int(r[3])==41 and int(r[5])==waits[key] for r in rows),"counts")
        check(key=="F" or raw==baseline,"exactness")
        y=np.frombuffer(raw,dtype="<f4").reshape(target.shape)
        d=y.astype("f8")-target
        err=float(np.max(np.abs(d)))
        rel=float(np.max(np.linalg.norm(d,axis=1)/np.linalg.norm(target,axis=1)))
        drift=float(np.max(np.abs(y-np.frombuffer(baseline,dtype="<f4").reshape(y.shape))))
        check(err<1e-4 and rel<1e-4 and drift<1e-4,"source or baseline")
        print(key,"rows",len(rows),"waits",waits[key],"values",y.size,"source max_abs",err,
              "source worst relative L2",rel,"E141 max_abs",drift)
        results[key]=raw
    n=target[0].nbytes
    order=[(key,j) for j in rng.permutation(len(samples)) for key in "FE"]
    mixed,rows=run(exe,b"".join(key.encode()+messages[j] for key,j in order),"stream")
    check(len(rows)==64 and mixed==b"".join(results[k][j*n:(j+1)*n] for k,j in order),"mixed replay")
    reject(exe,"F",payload*2+messages[0],b"request limit",results["F"]*2)
    reject(exe,"F",messages[0][:-1],b"incomplete request")
    reject(exe,"stream",b"?",b"invalid schedule")
    for key in ("F","E"):
        for token in (-1,1124,1<<40):
            bad=messages[0][:-8]+token.to_bytes(8,"little",signed=True)
            reject(exe,key,bad,b"index outside tensor")
    with tempfile.TemporaryDirectory(dir=exe.parent) as tmp:
        d=Path(tmp)
        for f in exe.parent.iterdir():
            if f.name in ("resident","data.bin") or (f.suffix in (".archive",".metallib")
                                                      and f.name!="aux1.archive"):
                (d/f.name).hardlink_to(f)
        reject(d/"resident","F",messages[0],b"archive")
    print("PASS fresh references, exact M/E, 64 mixed replays, cap, malformed inputs, invalid IDs and missing archive")


if __name__=="__main__":
    test()
