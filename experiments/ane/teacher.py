"""E212. Capture the pre-vocabulary vectors that produced greedy target IDs."""
import json
from corpus import splits
from proposal import (BASE,FLAGS,ENV,Path,np,require,tempfile,subprocess,
                      digest,record,reference,snapshot)
from straight import linked
OUT=Path("build/ane/learned")
EOS=(151643,151645)

def collect(root,ids,k):
    data=b"".join(record(row,k) for row in ids)
    p=subprocess.run([root/"teacher","scores"],input=data,capture_output=True,env=ENV,timeout=240)
    require(p.returncode==0,p.stderr.decode()[-500:])
    a=np.frombuffer(p.stdout,dtype=[("id","<u4"),("state","<f4",1024)]).reshape(len(ids),k)
    require(np.isfinite(a["state"]).all() and (a["id"]<151936).all(),"teacher output")
    return a

def main(root):
    snapshot()
    train,cal,_=splits()
    require(set(json.loads(Path("models/qwen3/generation_config.json").read_text())["eos_token_id"])==set(EOS),"EOS")
    for tile in (True,False):
        _,calls=linked(BASE,tile)
        require(calls[-1][1]==151936 and calls[-1][5]==0,"head")
    for p in BASE.iterdir():
        if p.name=="data.bin" or p.suffix in (".archive",".metallib",".inc"):
            (root/p.name).hardlink_to(p)
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-fobjc-arc","-ffp-contract=off",*FLAGS,
                    "-DAIOS_JOIN_KV","-DAIOS_TEACHER","-framework","Metal","-framework","Foundation",
                    "-iquote",root,"experiments/graph/window.mm","-o",root/"teacher"],check=True)
    print("teacher",digest((root/"teacher").read_bytes()))
    # Both row and padded-tile prefill. Cross-check the state orientation by
    # recomputing the full vocabulary on two different rows per request.
    probe=[train[0],train[3]*5,train[0]]
    check=collect(root,probe,5)
    gold=reference([(s,5) for s in probe])
    require(np.array_equal(check["id"],gold) and check[0].tobytes()==check[2].tobytes(),"reuse")
    w=np.memmap(BASE/"data.bin",mode="r",dtype="<u2",shape=(151936,1024))
    vectors=check["state"][:,[0,4]].reshape(-1,1024)
    scores=np.concatenate([vectors@((w[i:i+4096].astype("<u4")<<16).view("<f4")).T
                           for i in range(0,len(w),4096)],axis=1)
    require(np.array_equal(scores.argmax(1),np.array(gold)[:,[0,4]].ravel()),"head check")
    print("PASS six vocabulary maxima, row and tile, A/B/A")
    OUT.mkdir(exist_ok=True)
    meta={}
    for split,rows,k in (("train",train,48),("cal",cal,32)):
        parts=[]
        for i in range(0,len(rows),32):
            snapshot()
            block=collect(root,rows[i:i+32],k)
            parts.append(block)
            print(split,"requests",i+len(block),"hash",digest(block.tobytes()))
        values=np.concatenate(parts)
        np.save(OUT/(split+".npy"),values,allow_pickle=False)
        meta[split]=[digest(repr(rows).encode()),digest(values.tobytes())]
    (OUT/"teacher.json").write_text(json.dumps(meta))
    print("PASS captured",meta)
    snapshot()

if __name__=="__main__":
    with tempfile.TemporaryDirectory(dir="build/ane") as tmp:main(Path(tmp).resolve())
