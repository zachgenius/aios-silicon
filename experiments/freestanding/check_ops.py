"""Compile individual AArch64 operations and compare their results with NumPy."""
import ctypes as ct
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from build import HERE,check
sys.path.insert(0,str(HERE.parent/"graph"))
from ir import Graph,Value
from routing import lower_tuple
from typed_ops import READERS,kernel


def fixtures():
    rng=np.random.default_rng(540)
    def f(*s):
        return rng.standard_normal(s,dtype=np.float32)
    x=f(2,3,4)
    v=f(4)
    q=np.array([-511,-10,-1,0,1,10,511],dtype=np.float32)
    eps=np.array(1e-6,dtype=np.float32)
    weights=f(7,48)
    weights.view(np.uint32)[:]&=0xffff0000
    a=f(3,48)
    pos=np.array([0,6],dtype=np.int64)
    yield "linear",[a,weights],a@weights.T,{},1
    yield "embedding",[weights,pos],weights[pos],{},0
    yield "_to_copy",[pos],pos.astype(np.float32),{},None
    yield "add",[x,v],x+v,{},None
    yield "mul",[x,v],x*v,{},None
    yield "expand",[v],np.broadcast_to(v,x.shape),{},None
    yield "neg",[x],-x,{},None
    yield "sin",[q],np.sin(q),{},None
    yield "cos",[q],np.cos(q),{},None
    yield "transpose",[x],x.transpose(1,2,0),dict(axes=(1,2,0)),None
    yield "slice",[x],x[...,1::2],dict(axis=2,start=1,step=2),None
    yield "cat",[x,x],np.concatenate([x,x],axis=2),dict(axis=2),None
    yield "silu_mul",[x,v],x/(1+np.exp(-x))*v,{},None
    yield "rms_scale",[x,eps,v],v*x/np.sqrt((x*x).mean(axis=2,keepdims=True)+eps),{},None
    z=np.exp(x-x.max(axis=-1,keepdims=True))
    yield "softmax",[x],z/z.sum(axis=-1,keepdims=True),dict(axis=2),None
    a,b=f(2,1,3,5),f(1,4,5,6)
    yield "matmul",[a,b],a@b,{},None
    cache,row=f(1,3,7,4),f(1,3,1,4)
    want=cache.copy()
    want[:,:,6:7,:]=row
    yield "index_copy",[cache,pos[1:],row],want,{},None

    def half(*shape):
        return f(*shape).astype(np.float16).astype(np.float32)
    w=half(7,48)
    w[0,:4]=[0.,-0.,2**-24,-2**-14]
    bias=half(7)
    a=f(2,3,48)
    yield "linear",[a,w],a@w.T,{},(1,)
    yield "linear",[a,w,bias],a@w.T+bias,{},(1,2)
    yield "embedding",[w,pos],w[pos],{},(0,)
    g=Graph()
    data=f(2,7,3)
    src=g.input("x",data.shape,"float32")
    pieces=lower_tuple(g,"split_with_sizes",(src,[2,1,4],1),{})
    for piece,ref in zip(pieces,np.split(data,[2,3],axis=1),strict=True):
        yield "split",[data],ref,g.attrs[piece.slot],None
    h=f(4,512)
    h[1]=8
    h[2]*=1e-5
    h[3]+=7
    scale,shift=half(512),half(512)
    z=h.astype(np.float64)
    ref=(z-z.mean(-1,keepdims=True))/np.sqrt(z.var(-1,keepdims=True)+1e-5)
    yield "layer_norm",[h,scale,shift],(ref*scale+shift).astype(np.float32),dict(epsilon=1e-5),(1,2)
    q=np.linspace(-12,12,8193,dtype=np.float32)
    ref=np.array([0.5*t*math.erfc(-t/math.sqrt(2)) for t in q.tolist()],dtype=np.float32)
    yield "gelu",[q],ref,{},None


def main(tmp):
    source=['#define AIOS_KERNEL_TEST','#include "guest.cpp"',READERS]
    cases=list(fixtures())
    for j,(op,x,want,attrs,bf) in enumerate(cases):
        vals=[Value(i,a.shape,str(a.dtype)) for i,a in enumerate(x)]
        out=Value(9,want.shape,str(want.dtype))
        fmts=tuple("fp16" if isinstance(bf,tuple) and i in bf else
                   "bf16" if i==bf else v.dtype for i,v in enumerate(vals))
        source.append('extern "C" '+kernel("test"+str(j),op,vals,out,attrs,fmts))
    for op,attrs in [("unknown",{}),("softmax",{"axis":0}),("slice",{"axis":2,"start":5,"step":1})]:
        v=Value(0,(2,3,4),"float32")
        try:
            kernel("reject",op,[v],v,attrs,("float32",))
        except ValueError:
            continue
        raise AssertionError(op)
    x=Value(0,(1,16),"float32")
    w=Value(1,(4,16),"float32")
    y=Value(2,(1,4),"float32")
    for op,args,target,attrs,fmts in [
        ("split",[x],y,{},("float32",)),
        ("split",[x],y,dict(axis=1,start=13),("float32",)),
        ("linear",[x,w,y],y,{},("float32","fp16","fp16")),
        ("linear",[x,w],y,{},("float32","int64")),
        ("layer_norm",[x,x,x],x,dict(epsilon=-1.),("float32",)*3)]:
        try:
            kernel("reject",op,args,target,attrs,fmts)
        except ValueError:
            continue
        raise AssertionError(op)
    (tmp/"test.cpp").write_text("\n".join(source))
    subprocess.run(["xcrun","clang++","-std=c++20","-O3","-ffp-contract=off","-fno-builtin",
                    "-fno-strict-aliasing","-dynamiclib","-iquote",HERE,tmp/"test.cpp",
                    "-o",tmp/"test.dylib"],check=True)
    lib=ct.CDLL(str(tmp/"test.dylib"))
    for j,(op,x,want,attrs,bf) in enumerate(cases):
        if isinstance(bf,tuple):
            for i in bf:
                x[i]=x[i].astype(np.float16)
        elif bf is not None:
            x[bf]=(x[bf].view(np.uint32)>>16).astype(np.uint16)
        fn=getattr(lib,"test"+str(j))
        fn.argtypes=[ct.c_void_p]*(len(x)+2)
        fn.restype=None
        result=x[0] if op=="index_copy" else np.full(want.shape,np.nan,dtype=np.float32)
        error=ct.c_uint(0)
        def call():
            fn(*(a.ctypes.data for a in x),result.ctypes.data,ct.byref(error))
        call()
        check(not error.value,"unexpected error")
        np.testing.assert_allclose(result,want,rtol=2e-5,atol=1e-5,equal_nan=False)
        print(op,"max_abs",float(abs(result-want).max()))
        if op in ("embedding","index_copy"):
            x[1]=np.full_like(x[1],7)
            call()
            check(error.value==1,"missing bounds guard")
    print("PASS",len(cases),"ARM64 kernels, invalid indices and unsupported operations")


if __name__=="__main__":
    with TemporaryDirectory(dir="build/capture") as d:
        main(Path(d).resolve())
