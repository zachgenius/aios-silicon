"""Shape-checked tensor operations for recurrent and routed graphs."""
from math import prod
from ir import check,Value


def topk(g,x,k,dim=-1,largest=True,sorted=True):
    check(x.dtype=="float32" and x.shape and dim in (-1,len(x.shape)-1)
          and largest and sorted and isinstance(k,int) and 1<=k<=min(x.shape[-1],64),
          "expected sorted largest top-k on the final axis")
    n = x.shape[-1]
    shape = x.shape[:-1]+(k,)
    # A tie involving any selected rank is ambiguous across providers. Stop
    # the request rather than letting a different ID enter a downstream gather.
    body = f"""uint base=i/{k}*{n},idx=0;
    float ceiling=0.0f;
    for(uint rank=0;rank<=i%{k};++rank){{
        bool found=false,tie=false;
        float best=0.0f;
        for(uint j=0;j<{n};++j){{
            float score=a[base+j];
            if(!isfinite(score)){{bad(err);o[i]=0;return;}}
            if(rank && score>=ceiling)continue;
            if(!found||score>best){{best=score;idx=j;found=true;tie=false;}}
            else if(score==best)tie=true;
        }}
        if(!found||tie){{bad(err);o[i]=0;return;}}
        ceiling=best;
    }}
    o[i]=long(idx);"""
    ids = g.emit("topk_indices",[x],shape,body,"int64")
    return g.emit("topk_values",[x,ids],shape,f"o[i]=a[i/{k}*{n}+uint(b[i])];"),ids


def lower_tuple(g,op,args,kw):
    check(not kw,"tuple attributes")
    if op=="topk":
        return topk(g,*args)
    check(op in ("split","split_with_sizes") and len(args) in (2,3),"tuple operator "+op)
    x,sizes = args[:2]
    axis = args[2] if len(args)==3 else 0
    check(-len(x.shape)<=axis<len(x.shape),"split axis")
    axis %= len(x.shape)
    n = x.shape[axis]
    if op=="split":
        check(isinstance(sizes,int) and sizes>0 and (n+sizes-1)//sizes<=8192,"split size")
        sizes = [min(sizes,n-i) for i in range(0,n,sizes)]
    check(all(s>0 for s in sizes) and sum(sizes)==n,"split extents")
    stride = prod(x.shape[axis+1:])
    result = []
    start = 0
    for s in sizes:
        shape = x.shape[:axis]+(s,)+x.shape[axis+1:]
        body = f"o[i]=a[i/{s*stride}*{n*stride}+{start*stride}+i%{s*stride}];"
        result.append(g.emit("split",[x],shape,body,x.dtype,axis=axis,start=start))
        start += s
    return tuple(result)


def row_address(n,var):
    return (f"long row={var};if(row<0)row+={n};"
            f"if(row<0||row>={n}){{bad(err);o[i]=0;return;}}")


def lower_tensor(g,op,args,kw,shape,dtype):
    a = args[0]
    check(not kw or (op=="zeros_like" and kw=={"pin_memory":False}),"unsupported attributes "+op)
    if op in ("copy","type_as"):
        check(len(args)==2 and args[1].dtype==a.dtype==dtype,"copy or cast dtype")
        src = a if op=="type_as" else args[1]
        check(src.shape==shape,"broadcast copy")
        return src
    check(a.dtype==dtype=="float32","floating operator "+op)
    if op=="index":
        indices, = args[1]
        check(isinstance(indices,Value) and indices.dtype in ("int32","int64") and a.shape,"row index")
        n = a.shape[0]
        width = prod(a.shape[1:])
        body = row_address(n,f"b[i/{width}]")+f"o[i]=a[uint(row)*{width}+i%{width}];"
        return g.emit("index_rows",[a,indices],indices.shape+a.shape[1:],body)
    if op=="conv1d":
        _,w,bias,stride,pad,dilation,groups = (*args,*[None,[1],[0],[1],1][len(args)-2:])
        batch,c,n = a.shape
        check(bias is None and groups==c and w.dtype==dtype and len(w.shape)==3 and
              w.shape[:2]==(c,1) and stride==dilation==[1] and pad==[0],"depthwise conv1d")
        k = w.shape[2]
        m = n-k+1
        check(m>0,"kernel extent")
        body = (f"uint base=i/{m}*{n}+i%{m},w=i/{m}%{c}*{k};float s=0;"
                f"for(uint j=0;j<{k};++j)s+=a[base+j]*b[w+j];o[i]=s;")
        return g.emit(op,[a,w],(batch,c,m),body)
    if op=="repeat_interleave":
        _,repeats,axis = args
        check(isinstance(repeats,int) and repeats>0 and -len(a.shape)<=axis<len(a.shape),"repeat axis")
        axis %= len(a.shape)
        stride = prod(a.shape[axis+1:])
        dims = a.shape[:axis]+(a.shape[axis]*repeats,)+a.shape[axis+1:]
        return g.emit(op,[a],dims,f"o[i]=a[i/{repeats*stride}*{stride}+i%{stride}];")
    if op=="sum":
        axis, = args[1]
        check(len(args) in (2,3) and -len(a.shape)<=axis<len(a.shape),"sum axis")
        axis %= len(a.shape)
        n = a.shape[axis]
        s = prod(a.shape[axis+1:])
        dims = a.shape[:axis]+((1,) if len(args)==3 and args[2] else ())+a.shape[axis+1:]
        body = (f"uint base=i/{s}*{n*s}+i%{s};float total=0;"
                f"for(uint j=0;j<{n};++j)total+=a[base+j*{s}];o[i]=total;")
        return g.emit(op,[a],dims,body,axis=axis)
    if op=="slice_scatter":
        check(2<=len(args)<=6 and shape==a.shape,"scatter destination")
        _,src,axis,start,end,step = (*args,*[0,None,None,1][len(args)-2:])
        check(type(axis) is int and -len(shape)<=axis<len(shape) and
              type(step) is int and 0<step<2**31 and src.dtype==dtype,"scatter slice attributes")
        axis %= len(shape)
        n = shape[axis]
        lo,hi,_ = slice(start,end,step).indices(n)
        w = len(range(lo,hi,step))
        check(w>0 and src.shape==shape[:axis]+(w,)+shape[axis+1:],"scatter slice shape")
        s = prod(shape[axis+1:])
        return g.emit(op,[a,src],shape,f"uint p=i/{s}%{n};"
                      f"o[i]=(p>={lo}&&p<{hi}&&(p-{lo})%{step}==0)?"
                      f"b[(i/{n*s}*{w}+(p-{lo})/{step})*{s}+i%{s}]:a[i];")
    if op=="select_scatter":
        _,src,axis,index = args
        check(-len(a.shape)<=axis<len(a.shape) and src.dtype==dtype,"scatter axis")
        axis %= len(a.shape)
        n = a.shape[axis]
        check(-n<=index<n and src.shape==a.shape[:axis]+a.shape[axis+1:],"scatter slice")
        s = prod(a.shape[axis+1:])
        return g.emit(op,[a,src],a.shape,f"o[i]=(i/{s}%{n}=={index%n})?b[i/{n*s}*{s}+i%{s}]:a[i];")
    if op=="softplus":
        check(len(args)==1,"default softplus only")
        return g.emit(op,[a],a.shape,"float x=a[i],z=exp(-abs(x));"
                      "o[i]=x>20.0f?x:max(x,0.0f)+(z<0.01f?z*(1.0f+z*(-0.5f+z/3.0f)):log(1.0f+z));")
    if op=="zeros_like":
        return g.emit(op,[a],a.shape,"o[i]=0.0f;")
    raise ValueError("unsupported data-dependent operator "+op)

def direct_products(g):
    """Eliminate private bank gathers feeding BxMxK by BxKxN products."""
    from indexed import dependencies
    from optimize import rewrite
    private = dependencies(g)
    edits,dead = {},set()
    for op,args,out,_ in g.calls:
        if op!="matmul" or len(args)!=2 or not g.attrs.get(out.slot,{}).get("matrix"):
            continue
        a,x = args
        if a.slot not in private:
            continue
        producer,src,y,_ = private[a.slot]
        if producer!="index_rows" or a!=y or len(a.shape)!=3 or len(x.shape)!=3:
            continue
        bank,ids = src
        batch,m,k = a.shape
        n = x.shape[-1]
        if (len(bank.shape)!=3 or bank.shape[1:]!=(m,k) or ids.shape!=(batch,) or
                x.shape!=(batch,k,n) or out.shape!=(batch,m,n) or
                ids.dtype not in ("int32","int64") or bank.dtype!="float32"):
            continue
        code = f"uint batch=i/{m*n};"+row_address(bank.shape[0],"b[batch]")
        code += (f"uint base=(uint(row)*{m}+i/{n}%{m})*{k};float s=0;"
                 f"for(uint j=0;j<{k};++j)s+=a[base+j]*c[(batch*{k}+j)*{n}+i%{n}];o[i]=s;")
        edits[out.slot] = ("selected_matmul",(bank,ids,x),code)
        dead.add(a.slot)
    return rewrite(g,edits,dead) if edits else g
