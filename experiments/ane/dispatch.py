"""E223. Schedule work already in hand. Model execution remains inside native workers."""
import sys
from dual import BASE,build,snapshot,digest,Path,np,require,invoke,ENV,packet,prompt,tempfile,parse
from proposal import reference,Tokenizer

PINS={"dual":"c24523ed546f4c3ed131d55e68923aba735f900dcbd72727ae9a2885ecbd908e",
      "frontier":"290dd72aa406c65a2404bb3b34a7005764ffa687043210a58e8a99add64c9bbc"}

def evidence():
    files={}
    for name,sha in PINS.items():
        p=Path(f"results/2026-12-24-{name}.txt")
        raw=p.read_bytes() if p.is_file() else b""
        if digest(raw)==sha:files[name]=raw.decode().splitlines()
    return files

def faster(x,y):
    # Require at least five paired wins and a 2% median saving in whole-job latency.
    return len(x)==len(y)==6 and sum(x>y)>=5 and np.median((x-y)/x)>.02

def policy(files):
    admitted=set()
    for name,lines in files.items():
        if not lines or lines[-1]!="Suite exit=0" or "Clean working tree" not in lines:continue
        if name=="dual":
            if not any(x.startswith("PASS bitwise logits ") for x in lines):continue
            shapes=[("short",16),("long",4096)]
        elif name=="frontier":
            if not any(x.startswith("PASS exact token histories") for x in lines):continue
            shapes=[("ane",None)]
        else:continue
        for key,length in shapes:
            samples=np.full((2,6),np.nan)
            for row in lines:
                if not row.startswith("trial "):continue
                _,trial,*fields=row.split()
                if int(trial)<0:continue
                if length and int(fields.pop(0))!=length:continue
                samples[int(fields[0]),int(trial)]=float(fields[1])
            if np.isfinite(samples).all() and samples.min()>0 and faster(*samples):admitted.add(key)
    return admitted

def choose(lengths,k,admitted,allow_ane=False,latency=False):
    require(1<=len(lengths)<=2 and 1<=k<=64 and all(1<=n<=32768 for n in lengths),"bounds")
    if len(lengths)==1 or latency or k!=33:return "serial"
    kind="short" if max(lengths)<32 else "long" if tuple(lengths)==(4096,512) else None
    if kind not in admitted:return "serial"
    if kind=="long" and allow_ane and "ane" in admitted:return "mixed"
    return "shared"

def execute(root,jobs,k,latency=False):
    routes=policy(evidence())
    choice=choose(list(map(len,jobs)),k,routes,ENV.get("WITH_ANE")=="1",latency)
    if choice=="serial":return choice,reference([(s,k) for s in jobs])
    if choice=="mixed":
        from frontier import frontier,FLAGS
        build(root,frontier(),FLAGS)
    else:build(root)
    raw,_=invoke(root/"dual","generate",packet(*jobs,k,15 if choice=="mixed" else 0))
    return choice,parse(raw,k)[0]

def test():
    files=evidence()
    admitted=policy(files)
    print("admitted",sorted(admitted))
    require(admitted=={"short","long"} and not policy({}) and
            not policy({"dual":files["dual"][:-1]}),"evidence")
    for length,k,allow,latency,expected in [
            ([8],33,True,False,"serial"),([8,8],33,True,True,"serial"),
            ([8,8],64,True,False,"serial"),([31,32],33,False,False,"serial"),
            ([4096,512],33,True,False,"mixed"),([4096,512],33,False,False,"shared"),
            ([4096,4096],33,True,False,"serial"),([32768],64,True,False,"serial")]:
        require(choose(length,k,admitted|{"ane"},allow,latency)==expected,"dispatch")
    require(choose([4096,512],33,admitted,True)=="shared","negative ANE evidence")
    print("PASS routing, unmeasured shapes, missing evidence, latency and private opt-in")
    tok=Tokenizer.from_file("models/qwen3/tokenizer.json")
    short=[tok.encode(s).ids for s in ("What is the sum of 53 and 84?","A garden needs sunlight because")]
    long=[prompt(4096),prompt(512)]
    for ids in long:ids[3]=42
    for inputs,expected in ((short[:1],"serial"),(short,"shared"),(long,"shared")):
        with tempfile.TemporaryDirectory(dir="build/ane") as tmp:
            choice,out=execute(Path(tmp).resolve(),inputs,33)
        require(choice==expected and out==reference([(s,33) for s in inputs]),"target")
        print("held out",list(map(len,inputs)),choice,digest(repr(out).encode()))
    print("PASS five independent outputs at 33 tokens")

if __name__=="__main__":
    snapshot()
    if len(sys.argv)==1:test()
    else:
        require(1<=len(sys.argv[1:])<=2,"one or two raw prompts")
        tok=Tokenizer.from_file("models/qwen3/tokenizer.json")
        with tempfile.TemporaryDirectory(dir="build/ane") as tmp:
            route,outputs=execute(Path(tmp).resolve(),[tok.encode(x).ids for x in sys.argv[1:]],33)
        print("route",route)
        for i,ids in enumerate(outputs):print(i,tok.decode(ids))
    snapshot()
