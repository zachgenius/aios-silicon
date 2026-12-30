"""E206. ANE embedding scores, fixed-budget verified VM choices."""
from pipeline import (BASE,ENV,Path,np,fp,require,digest,sys,snapshot,tempfile,subprocess)
from dataclasses import replace
from tokenizers import Tokenizer
import json,struct,time
sys.path.insert(0,"scripts")
import vm_choices as vm

def table():
    path=Path("models/qwen3/model.safetensors")
    with path.open("rb") as f:
        n=struct.unpack("<Q",f.read(8))[0]
        meta=json.loads(f.read(n))["model.embed_tokens.weight"]
    require(meta["shape"]==[151936,1024] and meta["dtype"]=="BF16","embedding")
    x=np.memmap(path,mode="r",dtype="<u2",offset=8+n+meta["data_offsets"][0],shape=(151936,1024))
    require(np.array_equal(x,np.memmap(BASE/"data.bin",mode="r",dtype="<u2",shape=x.shape)),"source equality")
    print("embedding",digest(memoryview(x)))
    return x

def bank(root,keys):
    require(keys.shape==(128,1024) and np.isfinite(keys).all(),"bank")
    keys.astype("<f2").tofile(root/"keys.bin")
    mil=Path("experiments/ane/query.mil").read_text().replace("2048","128")
    (root/"ffn.mil").write_text(mil)
    print("bank",digest((root/"keys.bin").read_bytes()))

def main(root,placement):
    snapshot()
    tok=Tokenizer.from_file("models/qwen3/tokenizer.json")
    x=table()
    def vec(text):
        ids=tok.encode(" "+text).ids
        v=fp(x[ids]).mean(0)
        return v/np.linalg.norm(v)
    cases=[]
    keys=np.zeros((128,1024))
    q=[]
    for name in ("challenge","ambiguity"):
        lines=[line.split("\t") for line in (vm.VM/"fixtures"/(name+".tsv")).read_text().splitlines()]
        for i,l in enumerate(lines):
            k=8*(name=="ambiguity")+i
            keys[k]=vec(l[0]+" "+l[1])
        for i,(job,gold,style) in enumerate(vm.panel(name)):
            base=8*(name=="ambiguity")+4*(i//8)
            for phrase in job.prompts:
                q.append(vec(phrase.removeprefix("To ").removesuffix(", I would use a")))
            cases.append((job,gold,style,base))
    bank(root,keys)
    queries=np.array(q,dtype="<f2")
    require(queries.shape==(64,1024),"batch")
    queries.T.tofile(root/"queries.bin")
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-fobjc-arc","-framework","Foundation",
                    "-framework","IOSurface","-framework","Metal","experiments/ane/rank.mm","-o",root/"probe"],check=True)
    if placement:
        from ffn_shared import profile
        profile(root,"rank PASS",3)
        return
    t=time.monotonic()
    out=subprocess.check_output([root/"probe","scores"],env=ENV,timeout=60)
    a=np.frombuffer(out,"<f2").reshape(128,64).T.astype("f8")
    b=queries.astype("f8")@keys.astype("<f2").astype("f8").T
    error=np.linalg.norm(a-b)/np.linalg.norm(b)
    print("cold process incl 3 batches ms",1000*(time.monotonic()-t),"relative",error,"hash",digest(out))
    require(error<.01 and np.isfinite(a).all(),"ranking error")
    paired=subprocess.run([root/"probe","bench"],env=ENV,timeout=60,capture_output=True,check=True)
    g,again=np.frombuffer(paired.stdout,"<f2").reshape(2,128,64).transpose(0,2,1).astype("f8")
    rel=np.linalg.norm(g-b)/np.linalg.norm(b)
    require(np.array_equal(again,a) and rel<.001,"paired checks")
    times=np.empty((16,2))
    logs=[line.split() for line in paired.stderr.decode().splitlines() if line.startswith("rank ")]
    require(len(logs)==32,"missing measurement")
    for i,(_,trial,route,value) in enumerate(logs):
        require(int(trial)==i//2 and int(route)==(i//2+i%2)%2,"panel order")
        times[int(trial),int(route)]=float(value)
    require(np.isfinite(times).all() and (times>0).all(),"time")
    print("GPU relative",rel,"warm GPU and ANE us",times.tolist())
    print("median GPU and ANE us",*np.median(times,axis=0),"ANE wins",sum(times[:,1]<times[:,0]))
    def jobs(matrix):
        result=[]
        for i,(job,gold,style,k) in enumerate(cases):
            prior=(tuple(matrix[2*i:2*i+2,k:k+4].ravel()) if matrix is not None else job.prior)
            result.append((replace(job,prior=prior,allowance=0),gold,style))
        return result
    cpu,ane=jobs(b),jobs(a)
    print("pair order agreement",sum(vm.rank(j.prior)==vm.rank(k.prior) for (j,*_),(k,*_) in zip(cpu,ane)),"of 32")
    for mode,items in (("symbolic",jobs(None)),("reference",cpu),("gpu",jobs(g)),("ane",ane)):
        for i,name in enumerate(("challenge","ambiguity")):
            group=items[i*16:(i+1)*16]
            rows=vm.run([j for j,_,_ in group],"check")
            vm.report(name,mode,group,rows)
    snapshot()

if __name__=="__main__":
    require(ENV.get("WITH_ANE")=="1","opt in")
    with tempfile.TemporaryDirectory(dir="build/ane") as tmp:
        main(Path(tmp).resolve(),sys.argv[1:]==["--placement"])
