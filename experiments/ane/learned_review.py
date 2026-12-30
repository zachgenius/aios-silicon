"""Post-run audit. Rebuild the target corpus, check complete pairs and measure vocabulary limits."""
from heldout import ROUTES,K,cases,splits,trim,snapshot,reference,Path,digest,require,np
from teacher import OUT
import sys

def audit(path):
    lines=path.read_text().splitlines()
    require(lines[-1]=="Suite exit=0" and "Clean working tree" in lines and
            "PASS 480 outputs, all equal to deployed greedy target after EOS trimming" in lines,
            "incomplete trace")
    _,_,test=splits()
    tags=[c for c,_ in cases()]
    require("test 96 length 8 31 "+digest(repr(test).encode()) in lines,"split")
    data={}
    for l in lines:
        if not l.startswith("row "):continue
        _,index,tag,route,n,*fields=l.split()
        i,r=int(index),int(route)
        v=np.array(fields,dtype=float)
        require(tag==tags[i] and int(n)==K and len(v)==9 and np.isfinite(v).all() and
                min(v)>=0 and v[0]>0 and v[2]>0 and (i,r) not in data,"invalid pair")
        _,_,_,_,groups,offers,kept,backs,_=v
        require(offers==3*groups and kept<=offers and backs<=groups and
                3*(groups-backs)<=kept<=offers-backs and groups+kept<=K-1,"prefix counts")
        if r in (2,7,8):require(K-1-groups-kept<4,"missing window")
        data[i,r]=v
    require(set(data)=={(i,r) for i in range(96) for r in ROUTES},"pair matrix")
    for r in ROUTES:
        a=np.array([data[i,r] for i in range(96)])
        base=np.array([data[i,0] for i in range(96)])
        groups,offers,kept,backs,rank=a[:,4:].sum(0)
        print("route",r,"attempts",int(groups),"accepted",int(kept),"of",int(offers),
              "full",int(groups-backs),"mean delivered per group",round(1+kept/groups,4) if groups else "NA",
              "discarded GPU rows",int(offers-kept),"total decode rows",int(96*(K-1)+offers-kept),
              "draft fraction",round(rank/a[:,2].sum(),5),
              "wall difference quartiles ms",np.percentile(a[:,0]-base[:,0],[25,50,75]).tolist())
    print("learned CPU/ANE matching counts",sum(np.array_equal(data[i,7][4:8],data[i,8][4:8]) for i in range(96)))
    snapshot()
    rows=[]
    for offset in (0,48):
        rows.extend(map(trim,reference([(ids,K) for ids in test[offset:offset+48]])))
    require("target "+digest(repr(rows).encode())+" early EOS 0" in lines and
            all(len(r)==K for r in rows),"target mismatch")
    vocab=(OUT/"vocab.bin").read_bytes()
    require(digest(vocab)=="dacc53c9cfed916e0f4141e911c4ffe9acbad3053c0f733d9952116842c9595b","vocabulary")
    present=np.isin(rows,np.frombuffer(vocab,"<u4"))
    # Condition on every possible start, not only groups actually reached.
    ceiling=np.cumprod(np.lib.stride_tricks.sliding_window_view(present[:,1:-1],3,axis=1),axis=2)
    print("possible starts",ceiling.shape[0]*ceiling.shape[1],"in-vocabulary prefix counts",
          ceiling.sum(axis=(0,1)).tolist(),"mean possible delivered",1+ceiling.sum(axis=2).mean())
    for name in dict.fromkeys(tags):
        indices=[i for i,tag in enumerate(tags) if tag==name]
        windows,offered,kept=np.sum([data[i,8][4:7] for i in indices],axis=0)
        print(name,"learned ANE kept",int(kept),"of",int(offered),"windows",int(windows),
              "vocab share",round(present[indices,1:].mean(),3),
              "paired wall wins",sum(data[i,8][0]<data[i,0][0] for i in indices))
    snapshot()
    print("PASS independent trace accounting and regenerated corpus hash")

if __name__=="__main__":audit(Path(sys.argv[1]))
