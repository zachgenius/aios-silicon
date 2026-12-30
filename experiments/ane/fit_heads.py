"""E212. Offline training of three future-token classifiers. No target parameter updates."""
import json
from corpus import splits
from teacher import OUT,EOS,np,require,digest,snapshot,Path

V=512

def read_data(split,ids):
    rows=np.load(OUT/(split+".npy"),allow_pickle=False)
    require(json.loads((OUT/"teacher.json").read_text())[split]==
            [digest(repr(ids).encode()),digest(rows.tobytes())],"different split or teacher")
    states=[]
    labels=[]
    for row in rows:
        stop=next((j+1 for j,k in enumerate(row["id"]) if k in EOS),len(row))
        if stop<4:continue
        states.append(row["state"][:stop-3])
        labels.append(np.stack([row["id"][i:stop-3+i] for i in (1,2,3)],axis=1))
    return np.vstack(states),np.vstack(labels)

def report(scores,y,ids):
    pred=ids[scores.reshape(-1,3,V).argmax(2)]
    prefix=np.cumprod(pred==y,axis=1)
    return list(map(int,prefix.sum(0)))

def fit():
    snapshot()
    train,cal,_=splits()
    x,y=read_data("train",train)
    z,valid=read_data("cal",cal)
    print("examples",len(x),len(z))
    freq=np.bincount(y.ravel(),minlength=151936)
    ids=np.argsort(-freq,kind="stable")[:V].astype("<u4")
    require(freq[ids[-1]]>0,"vocabulary")
    print("top",V,"cal coverage",np.isin(valid,ids).mean(axis=0))
    mean=x.mean(axis=0)
    scale=1/np.maximum(x.std(axis=0),1e-4)
    # Fold an intercept into the final component.
    scale[-1]=0
    mean*=scale
    mean[-1]=-1
    def norm(v):return (v*scale-mean).astype("<f2").astype("f4")
    x,z=norm(x),norm(z)
    truth=(y[:,:,None]==ids).reshape(len(y),-1).astype("f4")
    prior=truth.mean(0)
    print("unconditional prefix",report(np.tile(prior,(len(z),1)),valid,ids))
    best=-1
    def consider(name,weights):
        nonlocal best
        w=weights.astype("<f2")
        require(np.isfinite(w).all(),"weights")
        pred=z@w.astype("f4")
        totals=report(pred,valid,ids)
        print(name,"cal prefix",totals,"mean delivered",1+sum(totals)/len(valid))
        if sum(totals)>best:
            best=sum(totals)
            w.T.tofile(OUT/"heads.bin")
            (OUT/"winner").write_text(name)
    gram=x.T@x
    rhs=x.T@truth
    for coefficient in (64,512,4096,16384):
        w=np.linalg.solve(gram+coefficient*np.eye(1024,dtype="f4"),rhs)
        consider("ridge-"+str(coefficient),w*128)
    # Alternate fit with explicit softmax gradients. Skip out-of-vocabulary
    # labels at training time, count them as misses at validation time.
    rng=np.random.default_rng(212)
    w=np.zeros_like(rhs)
    for epoch in range(12):
        perm=rng.permutation(len(x))
        for j in range(0,len(x),256):
            ix=perm[j:j+256]
            a=x[ix]
            b=truth[ix].reshape(-1,3,V)
            s=(a@w).reshape(-1,3,V)
            e=np.exp(s-s.max(axis=2,keepdims=True))
            grad=e/e.sum(axis=2,keepdims=True)*b.sum(axis=2,keepdims=True)-b
            w-=.22*(a.T@grad.reshape(len(ix),-1)/len(ix)+.001*w)
        if epoch in (0,2,5,11):consider("softmax-"+str(epoch+1),w)
    np.stack([scale,mean]).astype("<f4").tofile(OUT/"transform.bin")
    ids.tofile(OUT/"vocab.bin")
    manifest={n:digest((OUT/n).read_bytes()) for n in ("transform.bin","vocab.bin","heads.bin","winner")}
    (OUT/"fit.json").write_text(json.dumps(manifest))
    print("selected",(OUT/"winner").read_text(),manifest)
    snapshot()

if __name__=="__main__":fit()
