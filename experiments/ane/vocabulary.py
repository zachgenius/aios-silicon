"""E217. Hold the data, features and training recipe fixed. Only change vocabulary."""
from fit_heads import OUT,read_data,splits,snapshot,np,digest,require

def run():
    snapshot()
    train,cal,_=splits()
    train_x,y=read_data("train",train)
    cal_x,labels=read_data("cal",cal)
    mean=train_x.mean(0)
    scale=1/np.maximum(train_x.std(0),1e-4)
    scale[-1]=0
    mean*=scale
    mean[-1]=-1
    def norm(v):return (v*scale-mean).astype("<f2").astype("f4")
    x,z=norm(train_x),norm(cal_x)
    freq=np.bincount(y.ravel(),minlength=151936)
    order=np.argsort(-freq,kind="stable")[:np.count_nonzero(freq)]
    print("train label types",len(order),"calibration positions",len(labels))
    for width in (128,256,512,len(order)):
        ids=order[:width]
        available=np.cumprod(np.isin(labels,ids),axis=1)
        truth=(y[:,:,None]==ids).reshape(len(y),-1).astype("f4")
        w=np.zeros((1024,width*3),"f4")
        rng=np.random.default_rng(212)
        for epoch in range(12):
            perm=rng.permutation(len(x))
            for j in range(0,len(x),256):
                ix=perm[j:j+256]
                a=x[ix]
                b=truth[ix].reshape(-1,3,width)
                s=(a@w).reshape(-1,3,width)
                e=np.exp(s-s.max(axis=2,keepdims=True))
                grad=e/e.sum(axis=2,keepdims=True)*b.sum(axis=2,keepdims=True)-b
                w-=.22*(a.T@grad.reshape(len(ix),-1)/len(ix)+.001*w)
        half=w.astype("<f2")
        sha=digest(half.T.tobytes())
        if width==512:require(sha==digest((OUT/"heads.bin").read_bytes()),"reproduction")
        scores=(z@half.astype("f4")).reshape(-1,3,width)
        hits=np.cumprod(ids[scores.argmax(2)]==labels,axis=1)
        require(np.all(hits<=available),"prefix bound")
        print("width",width,"bytes",half.nbytes,"possible",*available.sum(0),
              "ceiling",1+available.sum()/len(labels),"matched",*hits.sum(0),
              "mean",1+hits.sum()/len(labels),"digest",sha)
    snapshot()

if __name__=="__main__":run()
