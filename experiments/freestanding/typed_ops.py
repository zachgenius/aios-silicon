"""Lower typed one-row operations. Never inspect a graph's source snippets."""
from math import prod
import numpy as np
from ir import broadcast,check,coord,offset

READERS="""
struct BFloat {
    const unsigned short* p;
    float operator[](uint i) const {return __builtin_bit_cast(float,uint(p[i])<<16);}
};
"""


FP32_DOT = """
template<uint N> static inline float dot32(const float *x,const float *w){
    float sums[8]={};
#if defined(__aarch64__) || defined(__arm64__)
    using V = float __attribute__((ext_vector_type(4)));
    V lo={},hi={};
    for(uint j=0;j<N;j+=8){
        V a,b,c,d;
        __builtin_memcpy(&a,x+j,16);__builtin_memcpy(&b,w+j,16);
        __builtin_memcpy(&c,x+j+4,16);__builtin_memcpy(&d,w+j+4,16);
        asm("fmla %0.4s, %1.4s, %2.4s":"+w"(lo):"w"(a),"w"(b));
        asm("fmla %0.4s, %1.4s, %2.4s":"+w"(hi):"w"(c),"w"(d));
    }
    __builtin_memcpy(sums,&lo,16);__builtin_memcpy(sums+4,&hi,16);
#else
    for(uint j=0;j<N;j+=8)for(uint t=0;t<8;t++)sums[t]+=x[j+t]*w[j+t];
#endif
    float total=0;for(uint j=0;j<8;j++)total+=sums[j];return total;
}
"""


def operation(op,args,out,attrs,formats,*,context=None):
    """Return the number of independent rows or elements and the computation per index."""
    shapes=[v.shape for v in args]
    x=shapes[0]
    y=out.shape
    types=[v.dtype for v in args]
    check(out.dtype=="float32" and len(args)==len(formats) and 1<=len(args)<=4,"types")
    check(all(fmt==v.dtype or (fmt in ("bf16","fp16") and v.dtype=="float32")
              for v,fmt in zip(args,formats)),"encoding")
    check(all(0<v.count<2**32 for v in (*args,out)),"index width")
    if op=="embedding":
        check(types==["float32","int64"] and len(x)==2 and y==shapes[1]+x[1:],"embedding")
        n,k=x
        return out.count,(f"long j=b[i/{k}];if(j<0||j>={n}){{bad(err);return;}}"
                          f"o[i]=a[uint(j)*{k}+i%{k}];")
    if op=="_to_copy":
        check(types==["int64"] and x==y,"cast")
        return out.count,"o[i]=float(a[i]);"
    if op=="mask_prefix":
        check(types==["float32"] and len(x)==len(y)==4 and x[:3]==y[:3]==(1,1,1)
              and 2<=y[-1]<x[-1],"mask prefix")
        return out.count,"o[i]=a[i];"
    if op=="index_copy":
        # The caller proves single-writer in-place aliasing via state.transition.
        check(types==["float32","int64","float32"] and len(x)==4 and x==y and
              shapes[1]==(1,) and shapes[2]==x[:2]+(1,x[-1]),"KV append")
        n,w=x[-2:]
        if attrs.get("key_block"):
            check(n==context and n%16==0,"key block geometry")
            return args[2].count,(f"long j=b[0];if(j<0||j>={n}){{bad(err);return;}}"
                                  f"o[i/{w}*{n*w}+uint(j)/16*{16*w}+i%{w}*16+uint(j)%16]=c[i];")
        wrap=f"j%={n};" if context and context>n else ""
        return args[2].count,(f"long j=b[0];if(j<0||j>={context or n}){{bad(err);return;}}{wrap}"
                              f"o[(i/{w}*{n}+uint(j))*{w}+i%{w}]=c[i];")
    if op=="prefix_softmax":
        check(attrs.get("proven") and x==y and len(x)==4 and x[:1]==(1,) and x[2]==1
              and shapes[1:3]==[(1,1,1,context),(1,)] and x[-1]==context
              and types[:3]==["float32","float32","int64"] and shapes[3:] in ([],[()]),
              "unproven prefix softmax")
        scale="*d[0]" if len(args)==4 else ""
        # Only cache_values can see this row and it stops at the same cursor.
        # Preserve the summation order and the finite mask sentinel corner case.
        return x[1],(f"uint p=i*{context},live=uint(c[0])+1;"
                     "float peak=-INFINITY,s=0;"
                     f"for(uint j=0;j<live;j++){{float v=a[p+j]{scale}+0.f;"
                     "o[p+j]=v;peak=max(peak,v);}"
                     f"if(live<{context})peak=max(peak,-__FLT_MAX__);"
                     "for(uint j=0;j<live;j++){float v=exp(o[p+j]-peak);o[p+j]=v;s+=v;}"
                     f"if(peak==-__FLT_MAX__)for(uint j=live;j<{context};j++)s+=1.f;"
                     "for(uint j=0;j<live;j++)o[p+j]/=s;")
    if op=="normalized_values":
        check(attrs.get("proven") and len(x)==len(shapes[1])==4 and
              shapes[2]==(1,) and shapes[3:] in ([],[()]) and
              formats[:3]==("float32","float32","int64") and
              types[3:] in ([],["float32"]),"unproven normalized values")
        batch,banks,capacity,width=shapes[1]
        heads=x[1]
        check(batch==1 and heads%banks==0 and capacity==context and
              x==(1,heads,1,capacity) and y==(1,heads,1,width),"normalized value shape")
        scale="d[0]" if len(args)==4 else "1.f"
        return heads,(f"uint live=uint(c[0])+1;uint base=(i/{heads//banks})*{capacity*width};"
                      f"normalized_values<{width},{capacity}>(a+i*{capacity},b+base,"
                      f"o+i*{width},live,{scale});")
    if op in ("cache_scores","cache_values"):
        if op=="cache_scores" and attrs.get("causal_mask"):
            check(attrs.get("live_only") and attrs.get("key_block") and
                  shapes[3:]==[(1,1,1,context)] and formats[3:]==("float32",),"implicit mask")
            types,formats=types[:3],formats[:3]
        check(types==["float32","float32","int64"] and tuple(types)==formats and
              shapes[2]==(1,) and len(shapes[1])==len(x)==4,"cache operand types")
        batch,banks,capacity,width=shapes[1]
        heads=x[1]
        check(batch==1 and heads%banks==0 and 2<=capacity<=8192,"cache geometry")
        row=(1,heads,1,width)
        scores=(1,heads,1,capacity)
        start=(f"uint live=uint(c[0])+1;uint base=(i/{heads//banks})*{capacity*width};")
        if op=="cache_scores":
            check(x==row and y==scores,"cache scores")
            if attrs.get("key_block"):
                check(capacity==context and capacity%16==0,"key block geometry")
                limited=str(attrs["live_only"]).lower()
                return heads,start+f"key_scores<{width},{capacity},{limited}>(a+i*{width},b+base,o+i*{capacity},live);"
            if attrs.get("live_only"):
                return heads,(start+"for(uint t=0;t<live;t++){float sum=0;"
                              f"for(uint d=0;d<{width};d++)sum+=a[i*{width}+d]*b[base+t*{width}+d];"
                              f"o[i*{capacity}+t]=sum;}}")
            return heads,(start+f"for(uint t=0;t<{capacity};t++){{float sum=0;"
                          f"if(t<live)for(uint d=0;d<{width};d++)"
                          f"sum+=a[i*{width}+d]*b[base+t*{width}+d];o[i*{capacity}+t]=sum;}}")
        check(x==scores and y==row,"cache values")
        return heads,(start+f"float* dstRow=o+i*{width};"
                      f"for(uint d=0;d<{width};d++)dstRow[d]=0;"
                      f"for(uint t=0;t<live && t<{capacity};t++){{float p=a[i*{capacity}+t];"
                      f"for(uint d=0;d<{width};d++)dstRow[d]+=p*b[base+t*{width}+d];}}")
    check(all(t=="float32" for t in types),"arithmetic type")
    if op in ("conv_history","depthwise_silu","softplus","selective_state","state_readout"):
        from selective import operation as selective_op
        return selective_op(op,shapes,y,formats)
    if op in ("top_experts","top_probabilities","select_probabilities","expert_gate","expert_sum","diagonal_state"):
        from sparse_ops import operation as sparse_operation
        return sparse_operation(op,shapes,y,formats)
    if op=="linear":
        check(len(args) in (2,3) and len(x)>=2 and len(shapes[1])==2 and
              formats[0]=="float32" and formats[1] in ("bf16","fp16","float32"),"linear encoding")
        n,k=shapes[1]
        check(x[-1]==k and k%16==0 and y==x[:-1]+(n,),"linear geometry")
        check(len(args)==2 or shapes[2]==(n,),"linear bias")
        extra=",true" if formats[1]=="fp16" else ""
        bias=f"+c[i%{n}]" if len(args)==3 else ""
        if formats[1]=="float32":
            # Eight independent sums keep the original FP32 weight bytes.
            return out.count,f"o[i]=dot32<{k}>(a+(i/{n})*{k},b+(i%{n})*{k}){bias};"
        return out.count,f"o[i]=dot<{k}{extra}>(a+(i/{n})*{k},b.p+(i%{n})*{k}){bias};"
    if op=="matmul":
        check(len(args)==2 and min(map(len,shapes))>=2,"matrix rank")
        m,k=x[-2:]
        q,n=shapes[1][-2:]
        batch=np.broadcast_shapes(x[:-2],shapes[1][:-2])
        check(k==q and y==batch+(m,n),"matmul geometry")
        left,right=(broadcast(s[:-2],batch,"batch") for s in shapes)
        return out.count,(f"uint batch=i/{m*n},u=({left})*{m*k}+(i/{n}%{m})*{k},"
                          f"v=({right})*{k*n}+i%{n};float s=0;"
                          f"for(uint j=0;j<{k};j++)s+=a[u+j]*b[v+j*{n}];o[i]=s;")
    if op in ("softmax","rms_scale"):
        check(x and x==y,"row shape")
        n=x[-1]
        if op=="rms_scale":
            check(shapes==[x,(),(n,)],"RMS weights")
            body=(f"float sum=0;for(uint j=0;j<{n};j++)sum+=a[p+j]*a[p+j];"
                  f"float inv=1.f/sqrt(sum/{n}.f+b[0]);"
                  f"for(uint j=0;j<{n};j++)o[p+j]=c[j]*(a[p+j]*inv);")
        else:
            check(len(args)==1 and attrs["axis"]==len(x)-1,"softmax axis")
            body=(f"float peak=-INFINITY,s=0;for(uint j=0;j<{n};j++)peak=max(peak,a[p+j]);"
                  f"for(uint j=0;j<{n};j++){{float v=exp(a[p+j]-peak);o[p+j]=v;s+=v;}}"
                  f"for(uint j=0;j<{n};j++)o[p+j]/=s;")
        return out.count//n,f"uint p=i*{n};"+body
    if op=="layer_norm":
        eps=attrs.get("epsilon")
        check(x and x==y and shapes==[x,(x[-1],),(x[-1],)] and
              type(eps)==float and 0<eps<1,"affine layer norm")
        n=x[-1]
        return out.count//n,(
            f"uint p=i*{n};double total=0,ss=0;"
            f"for(uint j=0;j<{n};j++)total+=a[p+j];"
            f"float mu=float(total/{n});"
            f"for(uint j=0;j<{n};j++){{double v=double(a[p+j])-mu;ss+=v*v;}}"
            f"float inv=1.f/sqrt(float(ss/{n})+{eps:.10e}f);"
            f"for(uint j=0;j<{n};j++)o[p+j]=((a[p+j]-mu)*inv)*b[j]+c[j];")
    if op=="split":
        axis,start=attrs.get("axis"),attrs.get("start")
        check(len(args)==1 and len(y)==len(x) and type(axis)==type(start)==int and
              0<=axis<len(x) and 0<=start<=x[axis]-y[axis] and
              x[:axis]+x[axis+1:]==y[:axis]+y[axis+1:],"split range")
        stride=prod(x[axis+1:])
        block=y[axis]*stride
        return out.count,f"o[i]=a[i/{block}*{x[axis]*stride}+{start*stride}+i%{block}];"
    if op=="cat":
        check(attrs["axis"]==len(y)-1 and y and all(s[:-1]==y[:-1] for s in shapes)
              and sum(s[-1] for s in shapes)==y[-1],"concat")
        body=f"uint row=i/{y[-1]},col=i%{y[-1]};"
        start=0
        for name,s in zip("abcd",shapes):
            w=s[-1]
            body+=f"if(col<{start+w}){{o[i]={name}[row*{w}+col-{start}];continue;}}"
            start+=w
        return out.count,body
    if op=="slice":
        start,step=attrs["start"],attrs["step"]
        check(len(args)==1 and y and attrs["axis"]==len(y)-1 and x[:-1]==y[:-1] and
              type(start)==type(step)==int and step>0 and start>=0 and
              start+(y[-1]-1)*step<x[-1],"slice bounds")
        return out.count,f"o[i]=a[i/{y[-1]}*{x[-1]}+{start}+i%{y[-1]}*{step}];"
    if op=="transpose":
        axes=attrs["axes"]
        check(len(args)==1 and sorted(axes)==list(range(len(x))) and
              tuple(x[j] for j in axes)==y,"permutation")
        address=offset(x,[coord(y,axes.index(j)) for j in range(len(x))])
        return out.count,f"o[i]=a[{address}];"
    scalar={"expand":(1,"x"),"neg":(1,"-x"),"sin":(1,"sin(x)"),"cos":(1,"cos(x)"),
            "div":(2,"x/y"),"sigmoid":(1,"1.f/(1.f+exp(-x))"),
            "gelu":(1,"gelu(x)"),"add":(2,"x+y"),"mul":(2,"x*y"),"silu_mul":(2,"(x/(1.f+exp(-x)))*y")}
    check(op in scalar,"unsupported operation "+op)
    arity,expr=scalar[op]
    check(len(args)==arity and (op=="expand" or y==np.broadcast_shapes(*shapes)),"broadcast")
    values="".join(f"float {v}={p}[{broadcast(s,y)}];" for v,p,s in zip("xy","ab",shapes))
    return out.count,values+f"o[i]={expr};"


def kernel(name,op,args,out,attrs,formats,*,parallel=False,probe=False,context=None,feedback_heads=False):
    count,body=operation(op,args,out,attrs,formats,context=context)
    declarations=[]
    for p,fmt in zip("abcd",formats):
        if fmt in ("bf16","fp16"):
            reader="Half" if fmt=="fp16" else "BFloat"
            declarations.append(f"{reader} {p}{{reinterpret_cast<const unsigned short*>(p{p})}};")
        else:
            t={"float32":"float","int64":"long"}[fmt]
            declarations.append(f"auto {p}=reinterpret_cast<const {t}*>(p{p});")
    params="".join(f"const unsigned char* p{p}," for p in "abcd"[:len(args)])
    if op=="normalized_values":
        # Only the proven, lane-local, single-use score operand is writable.
        params=params.removeprefix("const ")
        declarations[0]="auto a=reinterpret_cast<float*>(pa);"
    loop=f"for(uint i=0;i<{count};++i){{{body}}}"
    if feedback_heads and count>=4:
        check(parallel and (op=="normalized_values" or
              (op=="cache_scores" and attrs.get("key_block"))),"head dispatch requires independent attention rows")
        loop=(f"if(c[0]>=256){{attention_heads<{count}>([&](uint i){{{body}}});}}"
              f"else{{{loop}}}")
    if parallel and op=="linear":
        dispatch=f"parallel_rows<{count}>("
        if probe:
            n,k=args[1].shape
            check(n==count and 128<=n<=262144 and k<=16384,"decode probe shape")
            half=str(formats[1]=="fp16").lower()
            dispatch=f"decode_probe::rows<{n},{k},{half}>(b.p,"
        loop=dispatch+f"[&](uint i){{{body}}});"
    return (f"__attribute__((noinline)) void {name}({params}unsigned char* dst,uint* err){{"
            +"".join(declarations)+"auto o=reinterpret_cast<float*>(dst);"
            +loop+"}")


def render(g,plan,pairs,capacity,*,projection="standard",shared=False,parallel=False,final_only=False,tile=1,probe=False,batch4=False,verify4=False,
                  draft_screen=False,defer_head=False):
    check(not (draft_screen and defer_head),"choose one proposal policy")
    check(not (draft_screen or defer_head) or verify4,"proposals require verify4")
    check(not verify4 or (tile==4 and not probe and not batch4),"invalid verifier mode")
    slots=plan["slots"]
    def slot(v):
        return slots[v.slot]
    if probe:
        matrices=[args[1] for op,args,_,_ in g.calls if op=="linear"]
        check(parallel and tile==1 and 0<len(matrices)<=1024 and
              all(v.slot in g.constants for v in matrices),"decode probe requires shared weights")
    scores=next(iter(g.outputs.values()))
    score_offset=slot(scores)["offset"]
    shift=0
    if tile>1:
        from prompt_tiles import render_tile,tile_layout
        check(tile in (4,8,16,32) and parallel and final_only,"invalid prompt tile")
        _,score_offset,state=tile_layout(g,plan,tile)
        shift=state-plan["state_base"]
    def addr(v):
        if v.slot==scores.slot:
            return score_offset
        off=slot(v)["offset"]
        if shift and slot(v).get("persistent"):
            return off+shift
        return off
    rows=list(g.inputs.values())[:3]
    check(scores.shape[-1]>1 and slot(scores)["storage"]=="float32","vocabulary")
    def io(values):
        return ",".join(f"{{{addr(v)},{v.size}}}" for v in values)
    functions={}
    steps=[]
    names=[]
    for op,args,out,_ in g.calls:
        check(addr(out)>=plan["constant_bytes"] and slot(out)["storage"]==out.dtype,"output")
        if op in ("index_copy","diagonal_state","conv_history","selective_state"):
            check(pairs.get(out.slot)==args[0].slot and addr(args[0])==addr(out),"append alias")
        formats=tuple(slot(v)["storage"] for v in args)
        if op=="linear" and formats[1]=="float32":
            check(tile==1 and not (probe or batch4), "FP32 weights require single-row execution")
        attrs=g.attrs.get(out.slot,{})
        # The shared tile already uses attention_heads outside lane phases.
        # Only evaluate() calls these one-position cache read functions.
        heads=plan.get("feedback_heads",False) and (op=="normalized_values" or
               (op=="cache_scores" and attrs.get("key_block")))
        if heads:
            def distinct(a,b):
                return addr(a)+slot(a)["bytes"]<=addr(b) or addr(b)+slot(b)["bytes"]<=addr(a)
            check(shared and parallel and args[2]==g.inputs["position"]
                  and all(distinct(out,x) for x in args)
                  and (op!="normalized_values" or all(distinct(args[0],x) for x in args[1:])),
                  "overlapping feedback head buffers")
        code=kernel("compute",op,args,out,attrs,formats,parallel=parallel,probe=probe,
                    context=capacity,feedback_heads=heads)
        if op=="linear" and args[1].slot in plan.get("stripes",{}):
            n,k=args[1].shape
            distance=plan["panels"][args[1].slot][1]
            code=("__attribute__((noinline)) void compute(const unsigned char* x,const unsigned char* w,"
                  f"unsigned char* y,uint*){{panel_project<{n},{k},true,{distance}>(1,x,w,y);}}")
        name=functions.setdefault(code,"fn"+str(len(functions)))
        names.append(name)
        operands=",".join(f"m+{addr(v)}" for v in (*args,out))
        steps.append(f"    {name}({operands},err);"+(" if(*err)return;" if op in ("embedding","index_copy","top_experts","top_probabilities","select_probabilities","expert_gate","expert_sum") else ""))
    signature="static void evaluate(unsigned char* m,uint* err){"
    if final_only:
        # No uses after the last pure projection except reading the vocabulary.
        op,args,last,_=g.calls[-1]
        if op=="div":
            previous,_,unscaled,_=g.calls[-2]
            check(not (verify4 or batch4 or probe) and previous=="linear" and
                  args[0]==unscaled and args[1].count==1 and args[1].slot in g.constants
                  and all(v.slot!=unscaled.slot for v in list(g.outputs.values())[1:]),
                  "terminal score scaling")
            steps[-2]="    if(score)"+steps[-2].lstrip()
        check(op in ("linear","div") and last.slot==scores.slot and last.size==scores.size and
              all(v.slot!=last.slot for v in list(g.outputs.values())[1:]),"terminal vocabulary required")
        signature="#define AIOS_FINAL_ONLY 1\nstatic void evaluate(unsigned char* m,uint* err,bool score){"
        steps[-1]="    if(score)"+steps[-1].lstrip()
    extra=render_tile(g,plan,pairs,tile,names,addr,verify4=verify4,projection=projection,shared=shared) if tile>1 else []
    if batch4:
        from prompt_tiles import render_tile
        check(parallel and final_only and tile==1 and not probe,"invalid batch mode")
        extra=render_tile(g,plan,pairs,4,names,addr,independent=True)
    if draft_screen or defer_head:
        from draft_blocks import render_draft
        extra.extend(render_draft(g,plan,pairs,steps,addr,fixed=defer_head))
    print("typed calls",len(steps),"specializations",len(functions),"vocab",scores.count)
    headers=['#include "../baremetal/decode_probe.hpp"'] if probe else []
    if plan.get("stripes"):
        headers.append("template<uint N,uint K,bool Striped,uint Distance> static void panel_project(uint,const unsigned char*,const unsigned char*,unsigned char*);")
    if any(op=="linear" and slot(args[1])["storage"]=="float32" for op,args,_,_ in g.calls):
        headers.append(FP32_DOT)
    if any(attrs.get("key_block") for attrs in g.attrs.values()):
        headers.append('#include "../baremetal/attention.hpp"')
    if any(op in ("prefix_softmax","normalized_values") for op,_,_,_ in g.calls):
        headers.append("#define AIOS_PREFIX 1")
    if capacity>512:
        check(not (batch4 or probe or verify4),"extended context excludes batch, probe and verifier")
        marker = "AIOS_XL_REQUEST" if capacity>2048 else "AIOS_LONG_REQUEST"
        headers.extend(["#ifndef "+marker, '#error "requires extended request ABI"', "#endif"])
    if "memory_0" not in g.inputs and any(v.shape[2]<capacity for v in list(g.inputs.values())[3:]):
        headers.extend(["#ifndef AIOS_MASK_EXTENT", '#error "compact KV requires v0.5 guest"', "#endif"])
    return "\n".join([*headers,f"constexpr uint contextLimit={capacity};",
                      f"constexpr IO inputs[]={{{io(rows)}}},outputs[]={{{io([scores])}}};",READERS,
                      *("static "+code.replace("compute(",name+"(",1) for code,name in functions.items()),
                      signature,*steps,"}",*extra])
