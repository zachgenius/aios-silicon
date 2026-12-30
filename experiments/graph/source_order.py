"""Experimental arithmetic policies for checked graphs. No model identifiers."""
from collections import Counter
from ir import check


def ordered_mean(n):
    """Sixteen serial lanes. Fold up to sixteen groups of 256 elements."""
    check(n%16==0 and 16<=n<=4096,"ordered mean width")
    return f"""float totals[16]={{}};
    for(uint block=0;block<{n};block+=256){{
        float part[16]={{}};
        for(uint j=block;j<block+256 && j<{n};j+=16)
            for(uint k=0;k<16;k++)part[k]+=a[i*{n}+j+k];
        for(uint k=0;k<16;k++)totals[k]+=part[k];
    }}
    float sum=0;
    for(uint lane=0;lane<4;++lane){{
        float x=totals[lane]+totals[lane+4];
        x+=totals[lane+8];x+=totals[lane+12];sum+=x;
    }}
    o[i]=sum/{n}.0f;"""


# One correction for each rounded square root and division. Stay in the
# normal range when evaluating the residual. Handle extremes as before.
ROOT = """float x=a[i],q=sqrt(x);
if(!(x>=1.0e-20f && x<=1.0e20f)){o[i]=1.0f/q;return;}
q=fma(fma(-q,q,x),0.5f/q,q);
float inv=1.0f/q;
o[i]=fma(fma(-q,inv,1.0f),inv,inv);"""

# Reduce -x by k*ln(2). See calibrate_silu.py for the source FP32 fit.
COEFFICIENTS=(0.5,0.1666666716337204,0.041666485369205475,
              0.008333360776305199,0.0013930434361100197,0.0001985272392630577)
EXP_REDUCTION = """float k=rint(-x*1.442695040889f);
float r=fma(-k,0.693145751953125f,-x);
r=fma(-k,1.428606765330187e-6f,r);
float p=fma(r,%sf,%sf);
p=fma(r,p,%sf);
p=fma(r,p,%sf);
p=fma(r,p,%sf);
p=fma(r,p,%sf);""" % COEFFICIENTS[::-1]
SILU = """float x=a[i];
if(!(x>=-80.0f && x<=80.0f)){o[i]=x/(1.0f+exp(-x));return;}
%s
float d=1.0f+ldexp(1.0f+fma(r*r,p,r),int(k));
float y=x/d;
o[i]=fma(fma(-y,d,x),1.0f/d,y);""" % EXP_REDUCTION


def ordered_softmax(g):
    """Use the FP32 exponential fit and a four-lane sum on short last axes."""
    check(g.checked_math,"expected checked graph")
    count=0
    for i,(op,args,out,_) in enumerate(g.calls):
        n=out.shape[-1] if out.shape else 0
        if op!="softmax" or not 1<=n<=16 or g.attrs[out.slot]["axis"]!=len(out.shape)-1:
            continue
        # Padded scores below the FP32 exponential range contribute zero.
        # For <=3 live entries preserve the scalar sum, including its order.
        code=f"""uint base=i-i%{n};float m=a[base];
        for(uint j=1;j<{n};++j)m=max(m,a[base+j]);
        float t[4]={{}},num=0;uint live=0;
        for(uint j=0;j<{n};++j){{
            float x=m-a[base+j],v;
            if(x>80.0f)v=exp(-x);
            else{{
                {EXP_REDUCTION}
                v=ldexp(1.0f+fma(r*r,p,r),int(k));
            }}
            if(v!=0.0f)live=j+1;
            if(i==base+j)num=v;
            t[j%4]+=v;
        }}
        float d=live<=3?(t[0]+t[1])+t[2]:(t[0]+t[2])+(t[1]+t[3]);
        float inv=1.0f/d;
        inv=fma(fma(-d,inv,1.0f),inv,inv);
        o[i]=num*inv;"""
        g.calls[i]=(op,args,out,code)
        count+=1
    print("ordered softmax",count)
    return count


def short_attention(g):
    """Match short source attention scores at the live cache width, not padded width."""
    check(g.checked_math,"expected checked graph")
    position=g.inputs.get("position")
    check(position is not None and position.shape==(1,) and position.dtype=="int64","step position")
    by_slot={y.slot:(op,args) for op,args,y,_ in g.calls}
    count=0
    for i,(op,args,out,_) in enumerate(g.calls):
        if op!="matmul" or len(args)!=2:
            continue
        a,b=args
        if len(a.shape)!=4 or a.shape[-2]!=1 or a.shape[:-2]!=b.shape[:-2]:
            continue
        k,n=b.shape[-2:]
        if k not in (64,128) or not 2<=n<=16:
            continue
        if g.attrs.get(b.slot,{}).get("axes")!=(0,1,3,2):
            continue
        trans,items=by_slot[b.slot]
        if trans!="transpose" or items[0].shape!=(*a.shape[:-2],n,k):
            continue
        origin,inputs=by_slot.get(items[0].slot,(None,None))
        if origin=="expand":
            origin,inputs=by_slot.get(inputs[0].slot,(None,None))
        if (origin!="index_copy" or inputs[1]!=position or inputs[0].shape[-2:]!=(n,k)
                or inputs[2].shape[-2:]!=(1,k)):
            continue
        # Synthetic bmm probes show a change after three 128-wide or six
        # 64-wide columns. In the vector path round the last product before
        # adding. A trailing unpaired column has a different horizontal fold.
        code=f"""\n#pragma clang fp contract(off)\nif(c[0]<0 || c[0]>={n}){{bad(err);o[i]=0;return;}}
        uint live=uint(c[0])+1,col=i%{n},l=i/{n}*{k},r=l*{n}+col;
        if(live<={384//k}){{
            float s=0;
            for(uint j=0;j<{k};++j)s=fma(a[l+j],b[r+j*{n}],s);
            o[i]=s;return;
        }}
        float t[4]={{}};
        for(uint j=0;j<{k-4};++j)t[j%4]=fma(a[l+j],b[r+j*{n}],t[j%4]);
        for(uint j={k-4};j<{k};++j)t[j%4]+=a[l+j]*b[r+j*{n}];
        o[i]=(live%2 && col+1==live)?(t[0]+t[2])+(t[1]+t[3]):(t[0]+t[1])+(t[2]+t[3]);"""
        g.calls[i]=(op,(*args,position),out,code)
        count+=1
    print("active score reductions",count)
    return count,ordered_softmax(g)


def ordered_projection(args,out,formats):
    """Spread one 64-chain 16-bit dot product over half a 32-lane SIMD group."""
    if formats[0]!="float32" or formats[1] not in ("bf16","fp16"):
        return None
    k=args[0].count
    check(len(args) in (2,3) and k%64==0 and out.count%16==0 and
          args[1].shape==(out.count,k) and out.count<(1<<27),"ordered SIMD dimensions")
    packed,load=(("ushort4","as_type<float4>(uint4(w[j])<<16)") if formats[1]=="bf16"
                 else ("half4","float4(w[j])"))
    # One lane owns four consecutive chains. Fold four quarters first,
    # then reduce consecutive groups of four. Keep scalar addition order.
    return f"""
    uint row=i/16, lane=i%16;
    device const float4* x=reinterpret_cast<device const float4*>(a);
    device const {packed}* w=reinterpret_cast<device const {packed}*>(b.p)+row*{k//4};
    float4 acc=0;
    for(uint j=lane;j<{k//4};j+=16){{
        float4 v={load};
        acc=fma(x[j],v,acc);
    }}
    ushort start=ushort(i&16u), q=start+ushort(lane%4);
    float4 t=simd_shuffle(acc,q);
    t+=simd_shuffle(acc,ushort(q+4));
    t+=simd_shuffle(acc,ushort(q+8));
    t+=simd_shuffle(acc,ushort(q+12));
    float part=((t.x+t.y)+t.z)+t.w;
    float s=0;
    for(ushort j=0;j<4;++j)s+=simd_shuffle(part,ushort(start+j));
    if(!lane)o[row]=s{' + c[row]' if len(args)==3 else ''};"""


def single_row(g,*,simd=False):
    """Match a one-row FP32 linear reduction observed on the M3 Max source host."""
    check(g.checked_math,"expected checked graph")
    count=0
    for i,(op,args,out,_) in enumerate(g.calls):
        if op!="linear" or len(args) not in (2,3):
            continue
        a,b=args[:2]
        k=a.shape[-1]
        if a.count!=k or len(b.shape)!=2 or k%64 or out.count%16:
            continue
        check(b.shape==(out.count,k),"projection shape")
        # 64 independent FMA chains. The fold order matters at FP32.
        code=f"""float t[64]={{}};
        for(uint j=0;j<{k};j+=64)
            for(uint p=0;p<64;++p)t[p]=fma(a[j+p],b[i*{k}+j+p],t[p]);
        for(uint p=0;p<16;++p)t[p]=((t[p]+t[p+16])+t[p+32])+t[p+48];
        float s=0;
        for(uint p=0;p<16;p+=4)s+=((t[p]+t[p+1])+t[p+2])+t[p+3];
        o[i]=s{' + c[i]' if len(args)==3 else ''};"""
        g.calls[i]=(op,args,out,code)
        if simd:
            g.attrs.setdefault(out.slot,{})["ordered_simd"]=True
        count+=1
    print("one-row reductions",count)
    return count


def apply(g,policy):
    check(g.checked_math and policy in ("mean","fp32","refined"),"arithmetic policy")
    changed=Counter()
    table=None
    for i,(op,args,y,body) in enumerate(g.calls):
        x=args[0]
        if policy=="refined" and op=="layer_norm":
            from affine_math import layer_norm
            n=x.shape[-1]
            if n in (64,128,256,512,1024):
                g.calls[i]=(op,args,y,layer_norm(n,g.attrs[y.slot]["epsilon"]))
                changed[op]+=1
        if policy=="refined" and op=="gelu" and x.count%4==0:
            from affine_math import GELU,gelu_table,gelu_metal
            if table is None:
                table=gelu_table(g,EXP_REDUCTION)
            g.attrs[y.slot]["cpu_body"]=GELU
            g.calls[i]=(op,(*args,table),y,gelu_metal(EXP_REDUCTION))
            changed[op]+=1
        if op=="mean" and x.shape and x.shape[:-1]==y.shape[:-1] and y.shape[-1:]==(1,):
            n=x.shape[-1]
            if n%16==0 and 16<=n<=4096:
                g.calls[i]=(op,args,y,ordered_mean(n))
                changed[op]+=1
        if op in ("rsqrt","silu") and policy in ("fp32","refined"):
            g.attrs[y.slot].pop("cpu_body")
            if policy=="refined":
                g.calls[i]=(op,args,y,ROOT if op=="rsqrt" else SILU)
            changed[op]+=1
    print("policy",policy,dict(changed))
