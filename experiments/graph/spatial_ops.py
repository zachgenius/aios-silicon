"""Inference-only spatial operations shared by exported forward graphs."""
from math import isfinite,prod
import numpy as np
from ir import check,spatial


def batch_norm(g,args,kw):
    x,weight,bias,mean,var,_,eps=args
    check(not kw and len(x.shape)>=2 and x.dtype=="float32","inference batch norm")
    channels=x.shape[1]
    for p in (weight,bias,mean,var):
        check(p is not None and p.shape==(channels,) and p.dtype=="float32" and
              p.slot in g.constants,"expected fixed batch norm parameters")
    variance=g.constants[var.slot].reshape(-1)
    check(isfinite(eps) and eps>0 and np.all(variance>=0),"batch norm variance")
    scale=g.constants[weight.slot].reshape(-1)/np.sqrt(variance+np.float32(eps))
    check(np.isfinite(scale).all(),"batch norm scale")
    # Keep the subtraction before scaling to avoid cancellation for large means.
    code=f"uint j=i/{prod(x.shape[2:])}%{channels};o[i]=(a[i]-b[j])*c[j]+d[j];"
    return g.emit("batch_norm",[x,mean,g.constant(scale),bias],x.shape,code)


def window(g,op,args,kw):
    a=args[0]
    check(not kw and a.dtype=="float32","fixed float attributes")
    if op=="hardtanh":
        _,lo,hi=(*args,*[-1.,1.][len(args)-1:])
        check(isfinite(lo) and isfinite(hi) and lo<=hi,"clamp bounds")
        return g.emit(op,[a],a.shape,f"o[i]=min(max(a[i],{float(lo)}f),{float(hi)}f);")
    check(len(a.shape)==4,"expected NCHW")
    n,c,h,w=a.shape
    if op=="max_pool2d":
        _,kernel,stride,pad,dilation,ceil=(*args,*[[],[0,0],[1,1],False][len(args)-2:])
        return spatial(g,"MaxPool",[a],dict(kernel_shape=kernel,strides=stride or kernel,
                       pads=[*pad,*pad],dilations=list(dilation),ceil_mode=ceil))
    if op=="pad":
        _,pad,mode,value=(*args,*["constant",None][len(args)-2:])
        check(mode=="constant" and len(pad)==4 and min(pad)>=0,"constant 2D padding")
        fill=0. if value is None else float(value)
        check(isfinite(fill),"nonfinite padding")
        if not any(pad):
            return a
        l,r,t,b=pad
        oh,ow=h+t+b,w+l+r
        code=(f"int y=int(i/{ow}%{oh})-{t},x=int(i%{ow})-{l};"
              f"o[i]=(y>=0&&y<{h}&&x>=0&&x<{w})?a[i/{oh*ow}*{h*w}+y*{w}+x]:{fill}f;")
    else:
        check(op=="adaptive_avg_pool2d","window type")
        oh,ow=args[1]
        check(min(oh,ow)>0 and max(oh*h+oh,ow*w+ow)<2**31,"adaptive window bounds")
        code=(f"int y=i/{ow}%{oh},x=i%{ow};"
              f"int t=y*{h}/{oh},endY=((y+1)*{h}+{oh-1})/{oh};"
              f"int l=x*{w}/{ow},endX=((x+1)*{w}+{ow-1})/{ow};"
              f"float sum=0;for(int r=t;r<endY;++r)for(int s=l;s<endX;++s)"
              f"sum+=a[i/{oh*ow}*{h*w}+r*{w}+s];o[i]=sum/float((endY-t)*(endX-l));")
    return g.emit(op,[a],(n,c,oh,ow),code)
