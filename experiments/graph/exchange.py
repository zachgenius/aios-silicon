"""ONNX import into the common tensor operations. No execution provider."""
from math import prod
import numpy as np
import onnx
from onnx import helper,numpy_helper
from ir import Graph,check,spatial


def lower(g,op,v,a,version):
    def array(x):
        check(x.slot in g.constants,"expected static shape tensor")
        return g.constants[x.slot].reshape(x.shape)
    def ints(x):
        return list(map(int,array(x).ravel()))
    if op=="Constant":
        return g.constant(numpy_helper.to_array(a["value"]))
    x=v[0]
    if op=="Identity":
        return x
    if op=="Shape":
        check(not a,"Shape attributes")
        return g.constant(np.array(x.shape,dtype=np.int64))
    if op=="Gather":
        check(a.get("axis",0)==0,"Gather axis")
        if all(t.slot in g.constants for t in v):
            return g.constant(np.take(array(x),array(v[1]),axis=0))
        return g.gather(*v)
    if op=="Slice":
        start,end=ints(v[1]),ints(v[2])
        axes=ints(v[3]) if len(v)>3 else range(len(start))
        steps=ints(v[4]) if len(v)>4 else [1]*len(start)
        idx=[slice(None)]*len(x.shape)
        for j,b,e,s in zip(axes,start,end,steps,strict=True):
            idx[j]=slice(b,e,s)
        return g.constant(array(x)[tuple(idx)])
    if op=="Concat":
        return g.constant(np.concatenate([array(t) for t in v],axis=a["axis"]))
    if op=="Unsqueeze":
        axes=a["axes"] if version<13 else ints(v[1])
        shape=list(x.shape)
        for j in sorted(k%(len(x.shape)+len(axes)) for k in axes):
            shape.insert(j,1)
        return x.view(shape)
    if op=="Reshape":
        check(not a.get("allowzero",0),"empty reshape")
        dims=[n or x.shape[i] for i,n in enumerate(ints(v[1]))]
        check(dims.count(-1)<=1 and min(dims,default=0)>=-1,"reshape")
        if -1 in dims:
            dims[dims.index(-1)]=x.count//(-prod(dims))
        return x.view(dims)
    if op=="Flatten":
        j=a.get("axis",1)
        return x.view((prod(x.shape[:j]),prod(x.shape[j:])))
    if op=="Cast":
        check(a["to"]==onnx.TensorProto.FLOAT,"only casts to FP32")
        return g.emit("cast",[x],x.shape,"o[i]=float(a[i]);")
    if op in ("Conv","MaxPool"):
        return spatial(g,op,v,a)
    if op=="Gemm":
        check(len(v) in (2,3) and all(len(t.shape)==2 for t in v[:2]),"Gemm matrices")
        def matrix(t,key):
            flag=a.get(key,0)
            check(flag in (0,1),"Gemm transpose")
            return g.permute(t,[1,0]) if flag else t
        def scale(t,key):
            val=a.get(key,1.0)
            check(np.isfinite(val),"Gemm coefficient")
            return t if val==1 else g.point("mul",t,g.constant(np.array(val,np.float32)))
        y=scale(g.matmul(matrix(x,"transA"),matrix(v[1],"transB")),"alpha")
        if len(v)==3:
            check(np.broadcast_shapes(y.shape,v[2].shape)==y.shape,"Gemm bias")
            y=g.point("add",y,scale(v[2],"beta"))
        return y
    if op=="MatMul":
        return g.matmul(*v)
    if op=="Transpose":
        return g.permute(x,a.get("perm",list(reversed(range(len(x.shape))))))
    if op=="LayerNormalization":
        j=a.get("axis",-1)
        eps=a.get("epsilon",1e-5)
        check(version>=17 and len(v) in (2,3) and -len(x.shape)<=j<len(x.shape),
              "LayerNormalization inputs or axis")
        check(a.get("stash_type",1)==1 and all(t.dtype=="float32" for t in v)
              and np.isfinite(eps) and eps>=0,"LayerNormalization requires FP32 and finite nonnegative epsilon")
        j%=len(x.shape)
        check(all(np.broadcast_shapes(x.shape,t.shape)==x.shape for t in v[1:]),"affine broadcast")
        rows=x.view((prod(x.shape[:j]),prod(x.shape[j:])))
        centered=g.point("sub",rows,g.reduce("mean",rows,1))
        variance=g.reduce("mean",g.point("mul",centered,centered),1)
        shifted=g.point("add",variance,g.constant(np.array(eps,np.float32)))
        normalized=g.point("div",centered,g.point("sqrt",shifted)).view(x.shape)
        y=g.point("mul",normalized,v[1])
        return g.point("add",y,v[2]) if len(v)==3 else y
    if op=="Softmax":
        j=a.get("axis",1 if version<13 else -1)
        if version<13:
            check(-len(x.shape)<=j<len(x.shape),"Softmax axis")
            j%=len(x.shape)
            rows=x.view((prod(x.shape[:j]),prod(x.shape[j:])))
            return g.reduce("softmax",rows,1).view(x.shape)
        return g.reduce("softmax",x,j)
    if op=="ReduceMean":
        j,=a["axes"] if version<18 else ints(v[1])
        return g.reduce("mean",x,j,a.get("keepdims",1))
    if op=="Pow":
        check(array(v[1]).item()==2,"only square supported")
        return g.point("mul",x,x)
    if op in ("Add","Sub","Div","Mul","Relu","Sigmoid","Tanh","Erf","Sqrt","Exp"):
        return g.point(op.lower(),*v)
    raise ValueError("unsupported ONNX operation "+op)


def read(path,sample):
    model=onnx.load(path,load_external_data=False)
    check(all(not t.external_data for t in model.graph.initializer),"external tensors unsupported")
    onnx.checker.check_model(model)
    version,=(s.version for s in model.opset_import if not s.domain)
    check(11<=version<=18,"opset range 11..18")
    g=Graph()
    env={t.name:g.constant(numpy_helper.to_array(t)) for t in model.graph.initializer}
    symbols={}
    for x in model.graph.input:
        check(x.name not in env,"overridable initializer")
        t=x.type.tensor_type
        dims=[]
        for i,d in enumerate(t.shape.dim):
            n=d.dim_value or sample[x.name].shape[i]
            if d.dim_param:
                check(symbols.setdefault(d.dim_param,n)==n,"symbolic extent conflict")
            dims.append(n)
        env[x.name]=g.input(x.name,dims,str(np.dtype(helper.tensor_dtype_to_np_dtype(t.elem_type))))
    for i,node in enumerate(model.graph.node):
        check(not node.domain and len(node.output)==1,"domain or multi-output node")
        attrs={a.name:helper.get_attribute_value(a) for a in node.attribute}
        try:
            names=list(node.input)
            if node.op_type in ("Gemm","LayerNormalization") and len(names)==3 and not names[-1]:
                names.pop()
            v=[env[k] for k in names]
            y=lower(g,node.op_type,v,attrs,version)
        except Exception as e:
            raise ValueError(f"node {i} {node.op_type}: {e}") from e
        env[node.output[0]]=y
    for o in model.graph.output:
        y=env[o.name]
        t=o.type.tensor_type
        check(str(np.dtype(helper.tensor_dtype_to_np_dtype(t.elem_type)))==y.dtype and
              len(t.shape.dim)==len(y.shape) and
              all(not d.dim_value or d.dim_value==n for d,n in zip(t.shape.dim,y.shape)),"output metadata")
        g.outputs[o.name]=y
    return g
