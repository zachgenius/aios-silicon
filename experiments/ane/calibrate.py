"""E213. Score every calibration state through the single-query native ABI."""
from fit_heads import OUT,V,read_data,splits,np,digest,snapshot,Path,require,json
from proposal import tempfile,subprocess,ENV,sys
from ffn_shared import profile

def stage(root):
    manifest=json.loads((OUT/"fit.json").read_text())
    require(manifest["heads.bin"]=="f27c045731529897e69473efb771f1312fd4a59e14d5a48698ae604d34885ab1","fit revision")
    for name in ("heads.bin","vocab.bin","transform.bin"):
        raw=(OUT/name).read_bytes()
        require(digest(raw)==manifest[name],"weights")
        (root/name).write_bytes(raw)
    text=Path("experiments/ane/query.mil").read_text().replace("2048",str(3*V))
    (root/"ffn.mil").write_text(text)
    print("weights",manifest["heads.bin"],"program",digest(text.encode()))

def run(root):
    snapshot()
    stage(root)
    _,cal,_=splits()
    x,y=read_data("cal",cal)
    x.tofile(root/"states.bin")
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-ffp-contract=off","-fobjc-arc",
                    "-framework","Foundation","-framework","IOSurface",
                    "experiments/ane/head_eval.mm","-o",root/"probe"],check=True)
    if sys.argv[1:]==["--placement"]:
        profile(root,"learned heads PASS",3)
        return
    ids=np.fromfile(root/"vocab.bin","<u4")
    scale,shift=np.fromfile(root/"transform.bin","<f4").reshape(2,1024)
    weights=np.fromfile(root/"heads.bin","<f2").reshape(V*3,1024)
    ref=(x*scale-shift).astype("f2").astype("f8")@weights.astype("f8").T
    ref=ref.reshape(-1,3,V)
    for mode in ("cpu","ane"):
        out=subprocess.check_output([root/"probe",mode],env=ENV,timeout=60)
        values=np.frombuffer(out,"<f4").reshape(ref.shape)
        err=np.linalg.norm(values-ref)/np.linalg.norm(ref)
        agreement=np.mean(values.argmax(2)==ref.argmax(2))
        require(err<.01 and agreement>.98,"score check")
        prefix=np.cumprod(ids[values.argmax(2)]==y,axis=1)
        print(mode,"score hash",digest(out),"relative",err,"top agreement",agreement,"prefix",prefix.sum(0))
        # Examine the minimum of the first two score gaps. The four-row
        # verifier must deliver roughly three useful tokens to beat serial.
        best=np.sort(values,axis=2)
        gap=(best[:,:2,-1]-best[:,:2,-2]).min(1)
        choices=[]
        for q in (0,.5,.75,.9,.95):
            threshold=np.quantile(gap,q)
            selected=gap>=threshold
            mean=1+prefix[selected].sum()/selected.sum()
            print(mode,"quantile",q,"threshold",threshold,"support",selected.sum(),"mean delivered",mean)
            if selected.sum()>=32 and mean>=3:choices.append(float(threshold))
        if mode=="ane":
            decision=min(choices) if choices else None
            print("admission threshold",decision)
            (OUT/"decision.json").write_text(json.dumps(dict(threshold=decision,weights=digest((root/"heads.bin").read_bytes()))))
    print("PASS native scores")
    snapshot()

if __name__=="__main__":
    require(ENV.get("WITH_ANE")=="1","opt in")
    with tempfile.TemporaryDirectory(dir="build/ane") as tmp:run(Path(tmp).resolve())
