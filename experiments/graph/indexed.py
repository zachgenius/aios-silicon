"""Fold one-use layout changes into a consumer's flat address calculation."""
from collections import Counter
from ir import broadcast,coord,offset
from optimize import rewrite


def dependencies(g):
    reads=Counter(x.slot for _,args,_,_ in g.calls for x in args)
    reads.update(x.slot for x in g.outputs.values())
    return {out.slot:(op,args,out,g.attrs.get(out.slot,{}))
            for op,args,out,_ in g.calls if reads[out.slot]==1}


def operand(v,producers,index):
    # A reshape can change rank at every edge, but preserves the flat index.
    code=""
    removed=set()
    for _ in range(3):
        if v.slot not in producers:
            break
        op,args,out,attrs=producers[v.slot]
        if op=="transpose" and "axes" in attrs:
            axes=attrs["axes"]
            addr=offset(args[0].shape,[coord(out.shape,axes.index(j),index) for j in range(len(axes))])
        elif op=="expand" and attrs.get("broadcast"):
            addr=broadcast(args[0].shape,out.shape,index)
        else:
            break
        code+=f"{index}={addr};"
        removed.add(v.slot)
        v=args[0]
    return v,code,removed


def matrices(g):
    producers=dependencies(g)
    edits={}
    dead=set()
    for op,args,out,_ in g.calls:
        if op!="matmul" or len(args)!=2 or not g.attrs.get(out.slot,{}).get("matrix"):
            continue
        a,b=args
        x,left,ls=operand(a,producers,"u")
        y,right,rs=operand(b,producers,"v")
        if not (ls or rs):
            continue
        m,k=a.shape[-2:]
        n=b.shape[-1]
        batch=out.shape[:-2]
        ia=broadcast(a.shape[:-2],batch,"batch")
        ib=broadcast(b.shape[:-2],batch,"batch")
        body=(f"uint batch=i/{m*n};uint l=({ia})*{m*k}+(i/{n}%{m})*{k};uint r=({ib})*{k*n};"
              f"float s=0;for(uint j=0;j<{k};++j){{uint u=l+j,v=r+j*{n}+i%{n};"
              f"{left}{right}s+=a[u]*b[v];}}o[i]=s;")
        edits[out.slot]=("indexed_matmul",(x,y),body)
        dead.update(ls|rs)
    return rewrite(g,edits,dead)


def pointwise(g):
    # Generate a scalar expression for small trees that move data between
    # last-axis segments. No knowledge of the origin or meaning of the data.
    private=dependencies(g)
    edits={}
    dead=set()
    for op,args,out,_ in reversed(g.calls):
        if (op not in ("add","sub") or out.slot in dead or
                not g.attrs.get(out.slot,{}).get("point")):
            continue
        used=set()
        inputs={}
        kinds=set()

        def leaf(x,i):
            if x.slot not in inputs:
                inputs[x.slot]=(x,chr(97+len(inputs)))
            return f"{inputs[x.slot][1]}[{i}]"

        def expr(x,i,depth):
            if depth>=5 or x.slot not in private or len(used)>=7:
                return leaf(x,i)
            kind,values,y,attrs=private[x.slot]
            if kind in ("neg","mul") and attrs.get("point"):
                used.add(y.slot)
                terms=[expr(v,i,depth+1) if v.shape==y.shape else
                       leaf(v,broadcast(v.shape,y.shape,i)) for v in values]
                return f"(-{terms[0]})" if kind=="neg" else f"({terms[0]}*{terms[1]})"
            if kind=="slice" and attrs.get("axis")==len(y.shape)-1 and attrs["step"]==1:
                src,=values
                w=y.shape[-1]
                used.add(y.slot)
                kinds.add(kind)
                return leaf(src,f"(({i})/{w}*{src.shape[-1]}+{attrs['start']}+({i})%{w})")
            if (kind=="cat" and attrs.get("axis")==len(y.shape)-1 and len(values)==2
                    and values[0].shape==values[1].shape):
                used.add(y.slot)
                kinds.add(kind)
                n=y.shape[-1]
                h=n//2
                j=f"(({i})/{n}*{h}+({i})%{h})"
                a,b=(expr(v,j,depth+1) for v in values)
                return f"(({i})%{n}<{h}?{a}:{b})"
            return leaf(x,i)

        if any(v.shape!=out.shape for v in args):
            continue
        lhs,rhs=[expr(v,"i",0) for v in args]
        if kinds!={"slice","cat"} or len(inputs)>4:
            continue
        sign="+" if op=="add" else "-"
        code=f"o[i]={lhs}{sign}{rhs};"
        edits[out.slot]=("indexed_point",tuple(v for v,name in inputs.values()),code)
        dead.update(used)
    return rewrite(g,edits,dead)


def softmax(g,window=False):
    # Normalize one row at a time. Fold a scale and broadcast add only
    # when both intermediates have exactly one reader and no reshapes.
    private=dependencies(g)
    edits={}
    dead=set()
    for op,args,out,_ in g.calls:
        if (op!="softmax" or g.attrs.get(out.slot,{}).get("axis")!=len(out.shape)-1
                or out.shape[-1]>(512 if window else 64) or out.count//out.shape[-1]>=1<<27):
            continue
        add=private.get(args[0].slot)
        if not (add and add[0]=="add" and add[3].get("point") and add[2]==args[0]):
            continue
        scaled,mask=add[1]
        mul=private.get(scaled.slot)
        if not (mul and mul[0]=="mul" and mul[3].get("point") and mul[2]==scaled):
            continue
        x,scale=mul[1]
        if scale.shape or x.shape!=out.shape or scaled.shape!=out.shape:
            continue
        operands=(x,scale,mask)
        edits[out.slot]=("scaled_softmax",operands,normalize(operands,False))
        dead.update([scaled.slot,add[2].slot])
    return rewrite(g,edits,dead)


def normalize(args,metal):
    x,_,mask=args
    n=x.shape[-1]
    value=f"a[p]*b[0]+c[{broadcast(mask.shape,x.shape,'p')}]"
    if metal and n>64:
        return f"""
        uint base=i/32*{n},lane=i%32;
        float z[{(n+31)//32}],peak=-INFINITY;
        for(uint j=lane;j<{n};j+=32){{uint p=base+j;z[j/32]={value};peak=max(peak,z[j/32]);}}
        peak=simd_max(peak);
        float sum=0;
        for(uint j=lane;j<{n};j+=32){{z[j/32]=exp(z[j/32]-peak);sum+=z[j/32];}}
        sum=simd_sum(sum);
        for(uint j=lane;j<{n};j+=32)o[base+j]=z[j/32]/sum;
        """
    if metal:
        # Inactive lanes contribute the identities to both reductions.
        return f"""
        uint base=i/32*{n},lane=i%32;
        float2 z=float2(-INFINITY);
        for(uint j=lane;j<{n};j+=32){{uint p=base+j;z[j/32]={value};}}
        float top=simd_max(max(z.x,z.y));
        z=exp(z-top);
        float t=simd_sum(z.x+z.y);
        for(uint j=lane;j<{n};j+=32)o[base+j]=z[j/32]/t;
        """
    return f"""
    uint base=i*{n};float top=-INFINITY;
    for(uint j=0;j<{n};++j){{uint p=base+j;float z={value};o[p]=z;top=max(top,z);}}
    float t=0;
    for(uint j=0;j<{n};++j){{float z=exp(o[base+j]-top);o[base+j]=z;t+=z;}}
    for(uint j=0;j<{n};++j)o[base+j]/=t;
    """


def lower(g,*,window=False):
    from routing import direct_products
    return matrices(direct_products(pointwise(softmax(g,window))))
