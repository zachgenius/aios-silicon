"""E207. Bounded retrieval draft and exact target check."""
from choices import table,bank,Tokenizer
from pipeline import (BASE,ENV,Path,np,fp,require,digest,sys,snapshot,tempfile,subprocess,prompt)
from straight import FLAGS
from test_window import record
import struct

def build(root,extra=(),source='experiments/graph/window.mm'):
    tok=Tokenizer.from_file("models/qwen3/tokenizer.json")
    embed=table()
    # Fixed text only. No target outputs or scores are used in constructing keys.
    strings=[" red blue green yellow"*6," one two three four five six seven eight nine ten"*3,
             "The capital of Italy is Rome. The capital of France is Paris. The capital of Germany is Berlin.",
             "def factorial(n):\n    if n <= 1:\n        return 1\n    return n * factorial(n - 1)\n",
             "Once upon a time there was a little girl who loved to play outside with her friends.",
             " ".join(str(i) for i in range(100))]
    items={}
    for text in strings:
        ids=tok.encode(text).ids
        for i in range(4,len(ids)-2):items.setdefault(tuple(ids[i-4:i]),ids[i:i+3])
    keys,values=zip(*list(items.items())[:128])
    rows=np.array([np.concatenate([fp(embed[t,j*256:(j+1)*256]) for j,t in enumerate(key)]) for key in keys])
    if "-DAIOS_POLICY" in extra:
        require(all(0<=v<151936 for item in (*keys,*values) for v in item),"proposal range")
        with (root/"policy.inc").open("a") as f:
            print("static constexpr unsigned dictionary[][7]={",file=f)
            for key,value in zip(keys,values,strict=True):
                print("{"+",".join(map(str,(*key,*value)))+"},",file=f)
            print("};",file=f)
    bank(root,rows/np.linalg.norm(rows,axis=1,keepdims=True))
    np.array(values,"<u4").tofile(root/"tokens.bin")
    for p in BASE.iterdir():
        if p.name=="data.bin" or p.suffix in (".archive",".metallib",".inc"):
            (root/p.name).hardlink_to(p)
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-fobjc-arc","-ffp-contract=off",*FLAGS,
                    "-DAIOS_JOIN_KV","-DAIOS_DRAFT",*extra,"-framework","Metal","-framework","Foundation",
                    "-framework","IOSurface","-iquote",root,source,"-o",root/"probe"],check=True)
    print("binary",digest((root/"probe").read_bytes()),"values",digest((root/"tokens.bin").read_bytes()))
    return [tok.encode(s).ids for s in (" red blue green yellow"*16,"The capital of Italy is",
            "A baker has 19 loaves and sells 7. How many are left?","def factorial(n):\n    if n")]

def request(ids,k,route):
    r=record(ids,k)
    return r[:8]+struct.pack("<I",route)+r[8:]

def unpack(line,ids,k):
    fields=line.split()
    require(len(fields)==7+k and tuple(map(int,fields[:2]))==(len(ids),k),"response")
    vals=np.array(list(map(float,fields[2:7])))
    tokens=list(map(int,fields[7:]))
    require(np.isfinite(vals).all() and min(vals)>0 and all(0<=v<151936 for v in tokens),"values")
    return tokens,vals

def reference(cases):
    result=subprocess.run([BASE/"window","generate"],input=b"".join(record(ids,k) for ids,k in cases),
                          env=ENV,capture_output=True,timeout=120,check=True)
    return [unpack(l,ids,k)[0] for l,(ids,k) in zip(result.stdout.splitlines(),cases,strict=True)]

def test(root,inputs):
    a,b,c,d=inputs
    cases=[(a,64),(b,16),(c,16),(d,12),([42],1),([42],2),([42],3),(b,5),(a,64)]
    expected=reference(cases)
    require(expected[0]==expected[-1],"baseline reuse")
    for route in (0,1,2,3,4):
        jobs=cases if route!=3 else cases[1:4]
        ref=expected if route!=3 else expected[1:4]
        p=subprocess.run([root/"probe","generate"],input=b"".join(request(ids,k,route) for ids,k in jobs),
                         env=ENV,capture_output=True,timeout=120)
        if p.returncode:print(p.stderr.decode()[-800:])
        require(p.returncode==0,"draft execution")
        logs=[s for s in p.stderr.decode().splitlines() if s.startswith("draft ")]
        require(len(logs)==(len(jobs) if route else 0),"accounting")
        for i,(line,(ids,k),target) in enumerate(zip(p.stdout.splitlines(),jobs,ref,strict=True)):
            tokens,t=unpack(line,ids,k)
            require(tokens==target,"target mismatch")
            if route:
                _,r,groups,offers,accepted,work,rollbacks,ms=logs[i].split()
                require(int(r)==route and int(accepted)+int(groups)<=k-1 and
                        (int(accepted)+int(groups)==k-1 or (route==4 and int(rollbacks)==1)) and
                        int(work)==int(offers)+int(groups)<=4*(k-1),"verification work")
                if route==3:require(int(accepted)==0 and int(rollbacks)==k-2,"bad proposal")
                if route==2 and i==0:require(int(accepted)>0,"positive control")
            print(i,digest(np.array(tokens,"<u4").tobytes())[:16],"submits",int(t[0]),logs[i] if route else "control")
    for hdr in ((32769,1,2),(1,65,2),(1,0,2),(1,1,5),(1,1,2,151936)):
        p=subprocess.run([root/"probe","generate"],input=struct.pack("<"+"I"*len(hdr),*hdr),
                         env=ENV,capture_output=True,timeout=10)
        require(p.returncode==1 and not p.stdout and any(m in p.stderr for m in
                (b"request bounds",b"draft header",b"token range")),"bad admission")
    print("PASS exact greedy output, reuse, rejection, invalid requests")

if __name__=="__main__":
    require(ENV.get("WITH_ANE")=="1","opt in")
    snapshot()
    with tempfile.TemporaryDirectory(dir="build/ane") as tmp:
        root=Path(tmp).resolve()
        inputs=build(root)
        if sys.argv[1:]==["--placement"]:
            from ffn_shared import profile
            (root/"sample.bin").write_bytes(request(inputs[0],5,2))
            profile(root,"draft PASS",1)
        else:test(root,inputs)
    snapshot()
