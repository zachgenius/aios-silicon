"""Check the exact dataflow that can use the dense, causal Metal backend."""
from collections import Counter
import json
from ir import check
from indexed import lower
from optimize import fuse
from state import transition


def pattern(g,width):
    tile=g.inputs["mask"].shape[-1]
    check(tile in (64,128,256,512) and width in (1,tile),"tile layout")
    pairs=transition(g,tile,width,window=True)
    reads=Counter(v.slot for _,args,_,_ in g.calls for v in args)
    reads.update(v.slot for v in g.outputs.values())
    mask=g.inputs["mask"]
    geometry=set()
    count=0
    for i,(kind,_,_,_) in enumerate(g.calls):
        if kind!="index_copy":
            continue
        if count%2:
            count+=1
            continue
        count+=1
        repeat=i+2<len(g.calls) and g.calls[i+2][0]=="expand"
        seq=g.calls[i:i+(10 if repeat else 8)]
        check([s[0] for s in seq]==["index_copy","index_copy"]+["expand"]*(2 if repeat else 0)+
              ["transpose","matmul","mul","add","softmax","matmul"],"unsupported cache consumer sequence")
        k,v=seq[:2]
        ke,ve=seq[2:4] if repeat else (k,v)
        tr,qk,scale,plus,sm,pv=seq[-6:]
        _,h,n,d=k[2].shape
        _,heads,t,dim=qk[1][0].shape
        check(n==tile and t==width and d==dim and d%16==0 and heads%h==0 and
              k[2].shape==v[2].shape==(1,h,n,d) and qk[1][0].shape==(1,heads,t,d),"head layout")
        geometry.add((heads,h,d))
        for src,e in ((k,ke),(v,ve)):
            check(src[2].slot in pairs and reads[src[2].slot]==2 and
                  src[1][2].shape==(1,h,t,d) and src[2].dtype==src[1][2].dtype=="float32","cache row")
            if repeat:
                check(e[1]==(src[2].view((1,h,1,n,d)),) and e[2].shape==(1,h,heads//h,n,d)
                      and g.attrs[e[2].slot]["broadcast"],"cache repeat")
            else:
                check(heads==h,"missing cache expansion")
        check(all(reads[s[2].slot]==1 for s in seq[2:-1]),"shared attention result")
        check(tr[1]==(ke[2].view((1,heads,n,d)),) and g.attrs[tr[2].slot]["axes"]==(0,1,3,2)
              and len(qk[1])==2 and qk[1][1]==tr[2] and qk[2].shape==(1,heads,t,n)
              and scale[1][0]==qk[2] and scale[1][1].shape==() and scale[1][1].slot in g.constants
              and plus[1]==(scale[2],mask) and sm[1]==(plus[2],) and g.attrs[sm[2].slot]["axis"]==3
              and pv[1]==(sm[2],ve[2].view((1,heads,n,d))) and pv[2].shape==(1,heads,t,d),
              "attention layout")
    check(count==len(pairs)==reads[mask.slot]*2 and len(geometry)==1,"heterogeneous or unused state")
    return geometry.pop()


def describe(raw,width,plan,pack_path=None,*,bound=False):
    g=fuse(raw)
    heads,h,d=pattern(g,width)
    g=lower(g,window=True)
    pairs=transition(g,g.inputs["mask"].shape[-1],width,window=True)
    indices={k:i for i,k in enumerate(pairs)}
    check(len(plan["slots"])==len(g.values),"schedule drift")
    fmt=lambda x:plan["slots"][x.slot]["storage"]
    codes=[(0,0,0)]*len(g.calls)
    groups=0
    for j,(kind,args,out,_) in enumerate(g.calls):
        if kind=="index_copy":
            codes[j]=(1,indices[out.slot],0)
        elif ((width>64 or bound and width>1) and kind=="slice" and j==len(g.calls)-2 and len(args)==1
              and args[0].shape==(1,width,out.count) and out.shape==(1,1,out.count)
              and fmt(args[0])==fmt(out)=="float32"
              and g.attrs[out.slot]==dict(axis=1,start=width-1,step=1)
              and g.calls[-1][0]=="linear" and g.calls[-1][1][0]==out
              and g.calls[-1][2]==next(iter(g.outputs.values()))):
            codes[j]=(6,out.count,0)
        elif kind=="scaled_softmax":
            q,k,s,_=g.calls[j-1]
            v,u,y,_=g.calls[j+1]
            check(q=="indexed_matmul" and (v==q or heads==h and v=="matmul") and args[0]==s and u[0]==out and
                  k[1].slot in pairs and u[1].slot in pairs and
                  k[0].shape==y.shape==(1,heads,width,d) and fmt(args[1])=="float32"
                  and fmt(k[0])=="float32" and args[2]==g.inputs["mask"],"lowered attention")
            codes[j-1]=(2,indices[k[1].slot],0)
            codes[j]=(3,0,0)
            codes[j+1]=(4,indices[u[1].slot],0)
            groups+=1
        elif (width>1 and kind=="linear" and len(args)==2 and len(args[1].shape)==2
              and fmt(args[0])=="float32" and fmt(args[1])=="bf16"):
            m,n=args[1].shape
            if out.count==width*m and not (m%16 or n%8):
                codes[j]=(5,m,n)
    check(groups*2==len(pairs),"incomplete attention coverage")
    print("rows",width,"schedule",Counter(c[0] for c in codes))
    if pack_path is not None:
        from pack_plan import write_packing
        write_packing(pack_path,g,codes,width)
    return (heads,h,d,len(pairs)),codes


def emit(root,graph,pre,maximum):
    tile=pre.inputs["position"].count
    header=[]
    geometries=set()
    for name,prefix,raw,width in [("decodeOps","",graph,1),("tileOps","prefill-",pre,tile)]:
        plan=json.loads((root/(prefix+"memory.json")).read_text())
        geom,codes=describe(raw,width,plan,root/"packing.inc" if width>64 else None)
        geometries.add(geom)
        data=",".join("{%d,%d,%d}"%c for c in codes)
        header.append(f"constexpr Action {name}[]={{{data}}};")
    check(len(geometries)==1 and maximum>=32768,"incompatible geometries")
    heads,h,d,count=geometries.pop()
    capacity=min(maximum,32768+63)
    cache=count*h*d*capacity*4
    scratch=heads*tile*capacity*4
    check(cache<=8<<30 and scratch<=544<<20 and d<=256,"window buffer limit")
    header.append(f"constexpr unsigned heads={heads},kv={h},dim={d},states={count},capacity={capacity};")
    meta=json.loads((root/"manifest.json").read_text())
    meta["window"]=dict(tile=tile,tail_min=32 if codes[-2][0]==6 else None)
    (root/"manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
    (root/"window.inc").write_text("\n".join(header)+"\n")
    print("PASS long schedule",heads,h,d,count,"capacity",capacity,"max cache bytes",cache)
