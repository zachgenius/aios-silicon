"""E214. Integrate native heads with verified windows and the exact CPU fallback."""
from calibrate import stage,OUT,require,digest,Path,np,ENV,tempfile,subprocess,json,snapshot
from proposal import build,reference,request,unpack,prompt
from corpus import splits
from four import lower
from teacher import EOS

def prepare(root,rows=4):
    lower(root,rows)
    (root/"learn").mkdir()
    stage(root/"learn")
    decision=json.loads((OUT/"decision.json").read_text())
    require(decision==dict(threshold=None,weights=digest((root/"learn/heads.bin").read_bytes())),
            "decision changed, review admission before running")
    print("learned auto admission OFF, diagnostic routes 7 and 8 forced")
    (root/"policy.inc").write_text("static constexpr bool share=true;\n")
    flags=("-DAIOS_WIDE","-DAIOS_POLICY","-DAIOS_LEARNED")
    if rows==2:
        # The first horizon occupies the first complete group of weight rows.
        p=root/"learn"/"heads.bin"
        p.write_bytes(p.read_bytes()[:512*1024*2])
        m=root/"learn"/"ffn.mil"
        m.write_text(m.read_text().replace("1536","512"))
        print("single head",digest(p.read_bytes()),"program",digest(m.read_bytes()))
        flags+=("-DAIOS_TWO",)
    return build(root,flags)

def trim(tokens,stop=-1):
    return tokens[:next((i+1 for i,v in enumerate(tokens) if v in EOS or v==stop),len(tokens))]

def check(root,rows=4):
    a,b,c,d=prepare(root,rows)
    _,cal,_=splits()
    cases=[(cal[0],k) for k in range(1,10)]+[(cal[1],13),(a,12),(cal[5],17),(b,9),
                                           (prompt(4096),7),(a,64),(cal[0],9)]
    expected=reference(cases)
    def run(jobs,audit=False,stop=-1):
        opts=dict(ENV)
        if audit:opts["AIOS_AUDIT_FOUR"]="1"
        if stop>=0:opts["AIOS_TEST_STOP"]=str(stop)
        p=subprocess.run([root/"probe","generate"],env=opts,capture_output=True,timeout=120,
                        input=b"".join(request(*cases[i],r) for i,r in jobs))
        if p.returncode:print(p.stderr.decode()[-800:])
        require(p.returncode==0,"diagnostic")
        windows=[int(s.split()[1]) for s in p.stderr.decode().splitlines() if s.startswith("windows ")]
        logs=[list(map(int,s.split()[1:7])) for s in p.stderr.decode().splitlines() if s.startswith("draft ")]
        for line,(i,r) in zip(p.stdout.splitlines(),jobs,strict=True):
            gold=trim(expected[i],stop)
            out,_=unpack(line,cases[i][0],len(gold))
            require(out==gold,"EOS or greedy")
        require(len(logs)==len(windows)==sum(r!=0 for i,r in jobs),"log coverage")
        print("cases",len(jobs),"audit",audit,"stop",stop,"windows",sum(windows),
              "accepted",sum(x[3] for x in logs),"rejections",sum(x[5] for x in logs))
        return logs
    # Start at the largest span to keep the private model resident.
    jobs=[(13,8)]+[(i,r) for i in (0,1,2,3,4,5,6,7,8,9,10,11,12,15) for r in (7,8)]+[(14,6)]
    logs=run(jobs,True)
    require(logs==run(jobs) and any(x[5] for x in logs) and any(x[3] for x in logs if x[0]==8),
            "audited replay divergence or missing coverage")
    # Inject a real target ID as a test stop in each slot of a successful
    # four-row window. The stock EOS set remains active too.
    require(len(set(expected[12][:5]))==5,"stop fixture")
    for stop in expected[12][:5]:
        run([(12,r) for r in (0,6,7,8)],stop=stop)
    for hdr in (request([42],5,9),request([42],65,8),request([151936],5,7)):
        p=subprocess.run([root/"probe","generate"],input=hdr,env=ENV,capture_output=True,timeout=10)
        require(p.returncode==1 and not p.stdout,"invalid request")
    print("PASS learned verification, states, short tails, synthetic EOS, isolation, bounds")

if __name__=="__main__":
    require(ENV.get("WITH_ANE")=="1","opt in")
    snapshot()
    with tempfile.TemporaryDirectory(dir="build/ane") as tmp:check(Path(tmp).resolve())
    snapshot()
