"""Typed, fixed-shape tensor operations shared by every importer."""
from dataclasses import dataclass
from math import prod
import numpy as np

TYPES = {"float32":"float","int64":"long","int32":"int","bool":"bool"}
MAX_BYTES = 6 << 30


def check(ok, message):
    if not ok:
        raise ValueError(message)


def shape_of(shape):
    shape=tuple(map(int,shape))
    check(len(shape)<=8 and all(0<n<2**31 for n in shape) and prod(shape)<=2**30,
          f"unsupported extent {shape}")
    return shape


@dataclass(frozen=True)
class Value:
    slot: int
    shape: tuple
    dtype: str

    @property
    def count(self):
        return prod(self.shape)

    @property
    def size(self):
        return self.count*np.dtype(self.dtype).itemsize

    def view(self,shape):
        shape=shape_of(shape)
        check(prod(shape)==self.count,"view size")
        return Value(self.slot,shape,self.dtype)


def coord(shape,axis,i="i"):
    return f"(({i})/{prod(shape[axis+1:])}%{shape[axis]})"


def offset(shape,coords):
    check(len(shape)==len(coords),"index rank")
    return "+".join(f"({c})*{prod(shape[j+1:])}" for j,c in enumerate(coords) if shape[j]!=1) or "0"


def broadcast(src,dst,i="i"):
    if src==dst:
        return i
    check(np.broadcast_shapes(src,dst)==dst,"broadcast")
    return offset(src,[coord(dst,j,i) for j in range(len(dst)-len(src),len(dst))])


class Graph:
    def __init__(self,*,checked_math=False):
        self.checked_math=checked_math
        self.values=[]
        self.constants={}
        self.inputs={}
        self.outputs={}
        self.calls=[]
        self.identity_views=set()
        self.attrs={}

    def value(self,shape,dtype):
        check(dtype in TYPES,f"unsupported dtype {dtype}")
        v=Value(len(self.values),shape_of(shape),dtype)
        self.values.append(v)
        return v

    def input(self,name,shape,dtype):
        check(name not in self.inputs,"duplicate input")
        self.inputs[name]=self.value(shape,dtype)
        return self.inputs[name]

    def constant(self,array):
        array=np.asarray(array)
        v=self.value(array.shape,str(array.dtype))
        self.constants[v.slot]=array
        return v

    def emit(self,op,inputs,shape,body,dtype="float32",**attrs):
        check(0<len(inputs)<=4 and len(self.calls)<8192,"dispatch limit")
        out=self.value(shape,dtype)
        self.calls.append((op,tuple(inputs),out,body))
        if attrs:
            self.attrs[out.slot]=attrs
        return out

    def point(self,op,*args):
        expressions={"add":"x+y","sub":"x-y","mul":"x*y","div":"x/y",
                     "pow":"pow(x,y)","sqrt":"sqrt(x)","rsqrt":"1.0f/sqrt(x)",
                     "silu":"x/(1.0f+exp(-x))","relu":"max(x,0.0f)",
                     "sigmoid":"1.0f/(1.0f+exp(-x))","tanh":"tanh(x)",
                     "neg":"-x","exp":"exp(x)","cos":"cos(x)","sin":"sin(x)",
                     "gelu":"0.5f*x*(1.0f+gauss(x*0.7071067811865475f))","erf":"gauss(x)"}
        shape=np.broadcast_shapes(*(a.shape for a in args))
        check(all(a.dtype=="float32" for a in args),"expected FP32 for "+op)
        code="".join(f"float {x}={p}[{broadcast(a.shape,shape)}];"
                     for x,p,a in zip("xy","ab",args))
        # ARM64 can evaluate these compound expressions with wider intermediates.
        # The output and all tensor storage remain FP32.
        attrs=dict(point=True)
        if self.checked_math and op in ("rsqrt","silu"):
            expr=("1.0/sqrt(double(x))" if op=="rsqrt" else
                  "double(x)/(1.0+exp(-double(x)))")
            attrs["cpu_body"]=code+"o[i]=float("+expr+");"
        return self.emit(op,args,shape,code+"o[i]="+expressions[op]+";",**attrs)

    def expand(self,a,shape):
        return self.emit("expand",[a],shape,f"o[i]=a[{broadcast(a.shape,shape)}];",a.dtype,
                         broadcast=True)

    def permute(self,a,axes):
        check(sorted(axes)==list(range(len(a.shape))),"permutation")
        shape=tuple(a.shape[j] for j in axes)
        index=offset(a.shape,[coord(shape,axes.index(j)) for j in range(len(axes))])
        y=self.emit("transpose",[a],shape,f"o[i]=a[{index}];",a.dtype,axes=tuple(axes))
        if [j for j in axes if a.shape[j]!=1]==[j for j,n in enumerate(a.shape) if n!=1]:
            self.identity_views.add(y.slot)
        return y

    def gather(self,a,index):
        check(index.dtype in ("int32","int64"),"gather index")
        n=a.shape[0]
        w=prod(a.shape[1:])
        return self.emit("embedding",[a,index],index.shape+a.shape[1:],
                         f"long row=b[i/{w}]; if(row<0 || row>={n}){{bad(err);o[i]=0;return;}}"
                         f"o[i]=a[uint(row)*{w}+i%{w}];",a.dtype)

    def matmul(self,a,b,bias=None,linear=False):
        check(a.dtype==b.dtype=="float32" and min(len(a.shape),len(b.shape))>=2,"matrix rank/type")
        m,k=a.shape[-2:]
        q,n=b.shape[-2:][::-1] if linear else b.shape[-2:]
        check(k==q,"matrix inner dimension")
        batch=np.broadcast_shapes(a.shape[:-2],b.shape[:-2])
        shape=batch+(m,n)
        ia=broadcast(a.shape[:-2],batch,"batch")
        ib=broadcast(b.shape[:-2],batch,"batch")
        col=f"(i%{n})*{k}+j" if linear else f"j*{n}+i%{n}"
        code=f"uint batch=i/{m*n};uint l=({ia})*{m*k}+(i/{n}%{m})*{k};uint r=({ib})*{k*n};"
        product=f"a[l+j]*b[r+{col}]"
        step=f"s=fma(a[l+j],b[r+{col}],s)" if self.checked_math else f"s+={product}"
        code+=f"float s=0;for(uint j=0;j<{k};++j){step};o[i]=s"
        if bias is not None:
            check(bias.dtype=="float32" and bias.shape==(n,),"linear bias")
            code+=f"+c[i%{n}]"
        return self.emit("linear" if linear else "matmul",[a,b]+([bias] if bias else []),shape,code+";",matrix=True)

    def reduce(self,op,a,axis,keep=True):
        check(a.dtype=="float32" and -len(a.shape)<=axis<len(a.shape),"reduction")
        axis%=len(a.shape)
        n=a.shape[axis]
        s=prod(a.shape[axis+1:])
        shape=a.shape[:axis]+((1,) if keep else ())+a.shape[axis+1:]
        if op=="softmax":
            code=f"uint base=i-(i/{s}%{n})*{s};float m=a[base];"
            code+=f"for(uint j=1;j<{n};++j)m=max(m,a[base+j*{s}]);float t=0;"
            code+=f"for(uint j=0;j<{n};++j)t+=exp(a[base+j*{s}]-m);o[i]=exp(a[i]-m)/t;"
            return self.emit(op,[a],a.shape,code,axis=axis)
        check(op=="mean","reduction type")
        code=f"uint base=i/{s}*{n*s}+i%{s};float t=0;"
        if self.checked_math and n>=128:
            # Compensate lost low bits before normalizing long rows.
            code+=(f"float lost=0;for(uint j=0;j<{n};++j){{float y=a[base+j*{s}]-lost;"
                   "float next=t+y;lost=(next-t)-y;t=next;}")
        else:
            code+=f"for(uint j=0;j<{n};++j)t+=a[base+j*{s}];"
        code+=f"o[i]=t/{n}.0f;"
        return self.emit(op,[a],shape,code)


def spatial(g,op,args,attrs):
    x=args[0]
    check(len(x.shape)==4 and all(v.dtype=="float32" for v in args),"NCHW FP32")
    n,cin,h,w=x.shape
    pool=op=="MaxPool"
    if pool:
        check(len(args)==1 and not attrs.get("ceil_mode",0) and not attrs.get("storage_order",0),"pool mode")
        cout=cin
        kh,kw=attrs["kernel_shape"]
    else:
        groups=attrs.get("group",1)
        check(len(args) in (2,3) and type(groups) is int and groups>0,"convolution groups")
        cout,channels,kh,kw=args[1].shape
        check(channels*groups==cin and cout%groups==0 and
              (len(args)<3 or args[2].shape==(cout,)),"convolution shape")
    sy,sx=attrs.get("strides",[1,1])
    check(min(kh,kw,sy,sx)>0 and attrs.get("dilations",[1,1])==[1,1],"window")
    mode=attrs.get("auto_pad",b"NOTSET")
    if mode in (b"SAME_UPPER",b"SAME_LOWER"):
        oh,ow=(h+sy-1)//sy,(w+sx-1)//sx
        extra=int(mode==b"SAME_LOWER")
        py=(max(0,(oh-1)*sy+kh-h)+extra)//2
        px=(max(0,(ow-1)*sx+kw-w)+extra)//2
    else:
        check(mode in (b"NOTSET",b"VALID"),"padding")
        py,px,ey,ex=attrs.get("pads",[0]*4)
        check(min(py,px,ey,ex)>=0,"negative padding")
        oh,ow=(h+py+ey-kh)//sy+1,(w+px+ex-kw)//sx+1
    init="-INFINITY" if pool else ("c[ch]" if len(args)==3 else "0.0f")
    code=f"""int ch=i/{oh*ow}%{cout},batch=i/{oh*ow*cout};
    int y=int(i/{ow}%{oh})*{sy}-{py},x=int(i%{ow})*{sx}-{px};
    float t={init};
    for(int r=0;r<{kh};++r)for(int s=0;s<{kw};++s){{
        if(y+r<0||x+s<0||y+r>={h}||x+s>={w})continue;
        int pos=(y+r)*{w}+x+s;
    """
    if pool:
        code+=f"t=max(t,a[(batch*{cin}+ch)*{h*w}+pos]);"
    else:
        base="" if groups==1 else f"ch/{cout//groups}*{channels}+"
        code+=f"""for(int k=0;k<{channels};++k)t+=a[(batch*{cin}+{base}k)*{h*w}+pos]*
                b[((ch*{channels}+k)*{kh}+r)*{kw}+s];"""
    return g.emit(op.lower(),args,(n,cout,oh,ow),code+"}o[i]=t;")
