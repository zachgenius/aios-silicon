"""Graph rewrites driven by dataflow and extents. No checkpoint names."""
from collections import Counter
from ir import Graph


def checked_compact(g):
    """Remove identity copies and combine consecutive, single-use products."""
    from ir import broadcast,check
    check(g.checked_math,"expected checked arithmetic")
    reads=Counter(x.slot for _,args,_,_ in g.calls for x in args)
    reads.update(x.slot for x in g.outputs.values())
    edits={}
    dead=set()
    for prev,nxt in zip(g.calls,g.calls[1:]):
        op,inputs,tmp,_=prev
        kind,args,out,_=nxt
        if (op!="mul" or kind!="mul" or tmp.slot in edits or reads[tmp.slot]!=1
                or tmp.shape!=out.shape or tmp not in args or
                any(g.attrs.get(v.slot)!={"point":True} for v in (tmp,out))):
            continue
        left,right=inputs
        other=args[1] if args[0]==tmp else args[0]
        x,y,z=[broadcast(v.shape,out.shape) for v in (left,right,other)]
        product=f"p*c[{z}]" if args[0]==tmp else f"c[{z}]*p"
        edits[out.slot]=("ordered_mul_pair",(left,right,other),
                         f"float p=a[{x}]*b[{y}];o[i]={product};")
        dead.add(tmp.slot)
    result=rewrite(g,edits,dead)
    result.checked_math=True
    print("checked compact",len(g.calls),"->",len(result.calls),"views",len(g.identity_views),"products",len(edits))
    return result


def fuse(g):
    # Replace six consecutive operations only when all intermediate values
    # have exactly one reader. Public outputs count as readers too.
    reads=Counter(x.slot for _,args,_,_ in g.calls for x in args)
    reads.update(x.slot for x in g.outputs.values())
    writers={v.slot:(op,args,v) for op,args,v,_ in g.calls}
    edits={}
    dead=set()
    for i,(op,args,y,_) in enumerate(g.calls):
        if op!="mul" or len(args)!=2:
            continue
        a,b=args
        if a.slot in writers:
            kind,src,result=writers[a.slot]
            if (kind=="silu" and reads[a.slot]==1 and result==a and
                src[0].shape==a.shape==b.shape==y.shape):
                dead.add(a.slot)
                edits[y.slot]=("silu_mul",(src[0],b),"float x=a[i];o[i]=(x/(1.0f+exp(-x)))*b[i];")
        if i<5:
            continue
        seq=g.calls[i-5:i+1]
        if [s[0] for s in seq]!=["mul","mean","add","rsqrt","mul","mul"]:
            continue
        if any(reads[s[2].slot]!=1 for s in seq[:-1]):
            continue
        sq,avg,plus,inv,scaled,_=seq
        x=sq[1][0]
        n=x.shape[-1] if x.shape else 0
        if not (n>1 and x.count//n<(1<<27) and sq[1]==(x,x) and avg[1]==(sq[2],) and
                avg[2].shape==x.shape[:-1]+(1,) and plus[1][0]==avg[2] and
                plus[1][1].shape==() and inv[1]==(plus[2],) and
                scaled[1]==(x,inv[2]) and b==scaled[2] and
                a.shape==(n,) and y.shape==x.shape):
            continue
        dead.update(e[2].slot for e in seq[:-1])
        code=(f"uint base=i*{n}; float s=0;for(uint j=0;j<{n};j++)s+=a[base+j]*a[base+j];"
              f"float scale=1.0f/sqrt(s/{n}.0f+b[0]);"
              f"for(uint j=0;j<{n};j++)o[base+j]=c[j]*(a[base+j]*scale);")
        edits[y.slot]=("rms_scale",(x,plus[1][1],a),code)
    print("fusion",len(g.calls),"->",len(g.calls)-len(dead)-len(g.identity_views),
          "dispatches",dict(Counter(x[0] for x in edits.values())))
    return rewrite(g,edits,dead)


def rewrite(g,edits,dead):
    new=Graph()
    mapped={v.slot:new.input(k,v.shape,v.dtype) for k,v in g.inputs.items()}
    for slot,array in g.constants.items():
        # Preserve the logical type independently of the physical storage.
        # A typed decoder can bind an original tensor without expanding it.
        v=g.values[slot]
        mapped[slot]=new.value(v.shape,v.dtype)
        new.constants[mapped[slot].slot]=array

    def resolve(v):
        return mapped[v.slot].view(v.shape)

    for op,args,y,body in g.calls:
        if y.slot in dead:
            continue
        if y.slot in getattr(g,"identity_views",set()):
            mapped[y.slot]=resolve(args[0]).view(y.shape)
            continue
        op,args,body=edits.get(y.slot,(op,args,body))
        attrs={} if y.slot in edits else g.attrs.get(y.slot,{})
        mapped[y.slot]=new.emit(op,[resolve(x) for x in args],y.shape,body,y.dtype,**attrs)
    new.outputs={name:resolve(v) for name,v in g.outputs.items()}
    return new


def rms_metal(n):
    # A complete SIMD group per row. No cross-group scratch or barriers.
    return (f"uint row=i/32,lane=i%32,base=row*{n};float s=0;"
            f"for(uint j=lane;j<{n};j+=32)s+=a[base+j]*a[base+j];"
            f"float scale=1.0f/sqrt(simd_sum(s)/{n}.0f+b[0]);"
            f"for(uint j=lane;j<{n};j+=32)o[base+j]=c[j]*(a[base+j]*scale);")


def projection(args,out,formats):
    # One complete SIMD group per output. Irregular shapes keep the scalar path.
    a,b=args[:2]
    if (len(b.shape)!=2 or formats[:2]!=("float32","bf16") or
            b.shape[1]%128 or out.count>=(1<<27)):
        return None
    rows,k=b.shape
    bias=f"+c[row]" if len(args)==3 else ""
    return f"""
    uint q=i/32,lane=i%32,row=q%{rows};
    device const ushort4* w=reinterpret_cast<device const ushort4*>(b.p)+row*{k//4};
    device const float4* x=reinterpret_cast<device const float4*>(a)+(q/{rows})*{k//4};
    float4 acc=0;
    for(uint j=lane;j<{k//4};j+=32){{
        float4 v=as_type<float4>(uint4(w[j])<<16);
        acc=fma(x[j],v,acc);
    }}
    float r=simd_sum((acc.x+acc.y)+(acc.z+acc.w));
    if(!lane)o[q]=r{bias};
    """
