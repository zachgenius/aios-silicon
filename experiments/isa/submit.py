"""E235. Confirm strict deployment and isolate the CPU wait between causal groups."""
from grouped import (BASE,ENV,Path,np,require,tempfile,subprocess,prompt,snapshot,folder,invoke,
                     link,compile_host,program,verify)
from tiles import bench,worker
from proposal import unpack

def run():
    snapshot()
    root=Path(tempfile.mkdtemp(dir="build/isa",prefix="submitted-")).resolve()
    previous=folder("grouped")
    link(root,previous)
    (root/"groups.json").hardlink_to(previous/"groups.json")
    (root/"straight.inc").write_text(program(root))
    compile_host(root,["-DAIOS_JOIN_KV","-DAIOS_GROUPED"])
    verify(root)
    lengths=[287,7,16,21,31]
    cases=[prompt(n) for n in lengths]
    gold=invoke(BASE,cases,8)
    for name in ("auto","submit"):
        scores=invoke(root,cases,8,name)
        require(scores.tobytes()==gold.tobytes(),"score drift")
        lines=invoke(root,cases,8,name,False).splitlines()
        for ids,line in zip(cases,lines,strict=True):
            out,v=unpack(line,ids,8)
            n=len(ids)
            first=int(v[0])-1
            require((first==1+n//256 if name=="submit" else first>1+n//256),"submissions")
            print("checked",n,name,"prefill submissions",first)
    # Test a standalone client without deployment-specific environment variables.
    client=[Path("build/capture/env/bin/python"),"-B","experiments/graph/generate.py",root,
            "models/qwen3/tokenizer.json","The capital of Italy is","--mode","window","--tokens","8"]
    env={k:v for k,v in ENV.items() if not k.startswith("AIOS_")}
    result=subprocess.run(client,env=env,capture_output=True,timeout=35,check=True)
    require(b"Rome" in result.stdout,"text")
    print("text",repr(result.stdout.decode()))
    Path("build/isa/submitted").write_text(str(root)+"\n")
    snapshot()
    t=bench({m:worker(root,m) for m in ("auto","submit")},cases,8,iterations=6,pause=.2)
    for n in lengths:
        a,b=[np.array(t[n,m]) for m in ("auto","submit")]
        print("timing",n,"paired first ratio",round(np.median(a[:,0]/b[:,0]),4),
              "wins first wall",int(sum(a[:,0]>b[:,0])),int(sum(a[:,2]>b[:,2])),"of 6")
    snapshot()
    print("PASS bounded inputs and one submission per short tail")

if __name__=="__main__":run()
