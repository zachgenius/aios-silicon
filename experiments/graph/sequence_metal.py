"""Lower a bounded sequence of *known* input rows, starting with zero state."""
from ir import check
from dense_graph import lower
from tile_build import kernel,shared_projection


def metal(types,body,threads,live=False):
    params=[f"device {typ}* p{i} [[buffer({i})]]" for i,typ in enumerate(types)]
    check(len(params)<=8 and 0<threads<2**32,"sequence kernel limits")
    if live:
        params.append("device const Tape* tape [[buffer(9)]]")
    params+=["device atomic_uint* err [[buffer(8)]]","uint i [[thread_position_in_grid]]"]
    return "("+",".join(params)+"){"+body+"}",threads


def state_kernel(g,r,n,stride,live=False,parallel=False):
    # Keep the final two real states. Later padded rows have no causal
    # path back to them. Parity matches the one-position replay schedule.
    count="tape->n" if live else str(n)
    if r.kind=="counter":
        return metal(["long"]*3,f"""
            p0[i]=i;p1[i]=i+1;
            if(i==0){{p2[({count}%2)*{stride//8}]={count};p2[((1+{count})%2)*{stride//8}]={count}-1;}}
        """,n,live)
    if r.kind=="window":
        b,c,k=r.old.shape
        return metal(["float"]*3,f"""
            uint row=i/{b*c*(k+1)},ch=(i/{k+1})%{b*c},j=i%{k+1};
            int t=int(row+j)-{k};
            float v=t<0?0.f:p0[uint(t)*{b*c}+ch];
            p1[i]=v;
            if(row+2>={count} && row<{count} && j>0)
                p2[((row+1)%2)*{stride//4}+ch*{k}+j-1]=v;
        """,n*b*c*(k+1),live)
    if r.kind=="indexed":
        b,h,m,w=r.old.shape
        # Preserve the original prefix visible at each row, including its
        # zero suffix. Support repeated indices and validate all positions.
        return metal(["long","float","float","float"],f"""
            float v=0.f;
            for(uint t=0;t<{n};++t){{
                long idx=p0[t];
                if(idx<0 || idx>={m}){{bad(err);return;}}
                if((i/{w})%{m}==uint(idx))
                    v=p1[(t*{b*h}+i/{m*w})*{w}+i%{w}];
                p2[t*{b*h*m*w}+i]=v;
                if(t+2>={count} && t<{count})p3[((t+1)%2)*{stride//4}+i]=v;
            }}
        """,b*h*m*w,live)
    check(r.kind=="column","unknown state operation")
    return scan(g,r,n,stride,live,parallel)


def scan(g,r,n,stride,live,parallel,*,feedback=False):
    # Synthesize the scalar expression at (head, k, column) from the IR.
    # The parallel variant distributes the reduction over 32 SIMD lanes.
    _,h,k,d=r.old.shape
    lanes=32 if parallel else 1
    check(k%lanes==0,"column lanes")
    count="tape->n" if live else str(n)
    element=f"state[j/{lanes}]"
    loop=f"for(uint j=lane;j<{k};j+={lanes})"
    names={r.old.slot:element}
    for i,v in enumerate(r.inputs):
        idx=f"t*{v.count}+head*{v.count//h}"
        if v.shape==(1,h,k,1):
            idx+="+j"
        elif v.shape[-1]==d:
            idx+="+col"
        names[v.slot]=f"p{i}[{idx}]"
    # Original multiplications stored an FP32 result before the next add.
    code=["\n#pragma clang fp contract(off)\n",
          f"uint cell=i/{lanes},lane=i%{lanes},head=cell/{d},col=cell%{d};float state[{k//lanes}]={{}};",
          f"for(uint t=0;t<{n};++t){{"]
    if feedback:
        check(n==1 and not live and stride is None,"feedback reads the incoming bank")
        code.append(f"{loop}{element}=p{len(r.inputs)}[(head*{k}+j)*{d}+col];")
    reads=0
    for i in r.ops:
        op,args,y,_=g.calls[i]
        var=f"x{len(names)}"
        a=names[args[0].slot]
        if op=="sum":
            code.append(f"float {var}=0;{loop}{var}+={a};")
            if parallel:
                code.append(f"{var}=simd_sum({var});")
            names[y.slot]=var
            reads+=1
        else:
            symbol={"mul":"*","sub":"-","add":"+"}[op]
            expr=f"({a}{symbol}{names[args[1].slot]})"
            if y==r.new:
                code.append(f"{loop}{element}={expr};")
                names[y.slot]=element
            elif y.shape==r.old.shape:
                names[y.slot]=expr
            else:
                code.append(f"float {var}={expr};")
                names[y.slot]=var
    check(reads>=2 and g.calls[r.ops[-3]][2]==r.new and
          g.calls[r.ops[-2]][1][0]==r.new,"terminal state projection")
    out=len(r.inputs)+int(feedback)
    base="" if feedback else f"((t+1)%2)*{stride//4}+"
    code.append(f"""
        if(!lane)p{out}[t*{h*d}+cell]={names[r.outputs[0].slot]};
        if(t+2>={count} && t<{count}){loop}
            p{out+1}[{base}(head*{k}+j)*{d}+col]={element};
    }}""")
    return metal(["float"]*(out+2),"".join(code),h*d*lanes,live)


def matrix_body(g,i,n,tile):
    from ir import Value
    op,(x,w),y,body=g.calls[i]
    m,k=w.shape
    a=Value(x.slot,(n,k),x.dtype)
    dst=Value(y.slot,(n,m),y.dtype)
    candidate=lower(g,op,(a,w),dst,("float32","bf16"),body,tile if min(m,k)>=(1024 if n>=32 else 128) else None)
    if candidate:
        loop,threads,info=candidate
        check(not info["scalar_outputs"] and not info["inner_tail"],"dense tail")
        return loop,threads


def paired_rows(g,left,right,n,slots,tile,mem):
    """Bind two independent products without packing their inputs or outputs."""
    for r in (left,right):
        if (r.kind!="rows" or getattr(r,"shader",None) or len(r.ops)!=1
                or len(r.inputs)!=2 or len(r.outputs)!=1):
            return
        op,args,y,_=g.calls[r.ops[0]]
        x,w=r.inputs
        if (op!="linear" or len(args)!=2 or w!=args[1] or w.slot not in g.constants
                or y!=r.outputs[0] or len(w.shape)!=2 or slots[w.slot]["storage"]!="bf16"
                or x.dtype!="float32" or y.dtype!="float32" or x.count!=args[0].count
                or (y.count,x.count)!=w.shape or x.count%128):
            return
    x,w0=left.inputs
    x1,w1=right.inputs
    if x!=x1 or x.slot in g.constants:return
    a,b=left.outputs[0],right.outputs[0]
    # The ordinary layout was planned before combining commands. Recheck
    # all read/write and write/write conflicts across the removed boundary.
    reads=[(mem(x),n*x.size),(mem(w0),2*w0.count),(mem(w1),2*w1.count)]
    for y in (a,b):
        start=mem(y)
        if any(start<off+size and off<start+n*y.size for off,size in reads):return
        reads.append((start,n*y.size))
    first=matrix_body(g,left.ops[0],n,tile)
    second=matrix_body(g,right.ops[0],n,tile)
    if not first or not second:return
    (u,nu),(v,nv)=first,second
    if nu%128 or nv%128 or nu+nv>=2**32:return
    # Branch only at a full 128-thread group boundary. Both products
    # see zero-based thread indices and the original output row strides.
    src=f"""(device float* a [[buffer(0)]],device ushort* w0 [[buffer(1)]],
        device ushort* w1 [[buffer(2)]],device float* o0 [[buffer(4)]],
        device float* o1 [[buffer(5)]],uint gid [[thread_position_in_grid]]){{
        if(gid<{nu}u){{uint i=gid; BFRead b{{w0}}; device float* o=o0; {u}}}
        else{{uint i=gid-{nu}u; BFRead b{{w1}}; device float* o=o1; {v}}}
    }}"""
    return src,nu+nv,[mem(x),mem(w0),mem(w1),None,mem(a),mem(b)]


def rows(g,r,n,slots,dense,*,tile=None,width=4):
    i,=r.ops
    op,args,y,body=g.calls[i]
    if op!="linear":
        pitches=[0]*5
        for j,v in [*enumerate(args),(4,y)]:
            if v.slot not in g.constants:
                pitches[j]=v.size
        src,threads=kernel(g,n,slots,i,pitches,{})
        return src.replace("err [[buffer(5)]]","err [[buffer(8)]]"),threads,False
    x,w=args
    m,k=w.shape
    check(x.count==k and y.count==m and w.slot in g.constants and k%128==0 and
          slots[w.slot]["storage"]=="bf16" and width in (2,4,8) and n%width==0,"projection layout")
    if dense:
        candidate=matrix_body(g,i,n,tile)
        if candidate:
            loop,threads=candidate
            src=f"(device float* a [[buffer(0)]],device ushort* raw [[buffer(1)]],device float* o [[buffer(4)]],uint i [[thread_position_in_grid]]){{BFRead b{{raw}};{loop}}}"
            return src,threads,True
    # Default to the four-row accumulator from E345. Issue all panels
    # together so the only changed variable is the contraction algorithm.
    dot=shared_projection(width,k,m,x.size,y.size)
    src=f"""(device float* rowsIn [[buffer(0)]],device ushort* raw [[buffer(1)]],
        device float* rowsOut [[buffer(4)]],uint i [[thread_position_in_grid]]){{
        uint gid=i%{m*32},panel=i/{m*32};
        device float* a=rowsIn+panel*{width*k};
        device float* o=rowsOut+panel*{width*m};
        BFRead b{{raw}};{dot}
    }}"""
    return src,n//width*m*32,False
