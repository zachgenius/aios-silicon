"""Cross-check generated indexing against independent NumPy results."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import numpy as np
from emit import build
from indexed import lower
from ir import Graph,check
from optimize import fuse


def execute(g,samples,refs):
    payload=b"".join(x.tobytes() for x in samples)
    expected=np.concatenate([x.ravel() for x in refs])
    with TemporaryDirectory(dir="build/capture") as d:
        root=Path(d)/"image"
        build(g,root,opt="indexed")
        for mode in ("cpu","gpu"):
            data=subprocess.check_output([root/"run",mode],input=payload)
            np.testing.assert_allclose(np.frombuffer(data,"<f4"),expected,rtol=1e-5,atol=2e-6,
                                       equal_nan=False,err_msg=mode)


def indexing():
    g=Graph()
    rng=np.random.default_rng(99)
    a=rng.normal(size=(1,7,3)).astype("float32")
    b=rng.normal(size=(2,2,5,7)).astype("float32")
    x=g.input("x",a.shape,"float32")
    y=g.input("y",b.shape,"float32")
    left=g.permute(x,[0,2,1])
    right=g.expand(y.view((2,2,1,5,7)),(2,2,3,5,7)).view((2,6,5,7))
    w=g.permute(right,[0,1,3,2])
    g.outputs["z"]=g.matmul(left,w)
    target=a.transpose(0,2,1)@b.repeat(3,axis=1).swapaxes(-1,-2)
    check([o for o,*_ in lower(fuse(g)).calls]==["indexed_matmul"],"layout fusion")
    execute(g,[a,b],[target])
    g.outputs["also"]=right.view((12,35))
    check([o for o,*_ in lower(fuse(g)).calls]==["expand","indexed_matmul"],"alias removed")
    execute(g,[a,b],[target,b.repeat(3,axis=1)])
    g.outputs["other"]=g.matmul(left,w)
    check(len(lower(fuse(g)).calls)==5,"shared result removed")
    execute(g,[a,b],[target,b.repeat(3,axis=1),target])
    print("PASS both operands, broadcast batch, reshaped expansion, transposes, multiple readers and exposed views")


def trees():
    from capture import lower_op
    g=Graph()
    samples=[]
    refs=[]
    rng=np.random.default_rng(100)

    def input_array(shape):
        x=rng.normal(size=shape).astype("float32")
        samples.append(x)
        return x,g.input(str(len(samples)),shape,"float32")

    def scale_add(x,s,m):
        return g.point("add",g.point("mul",x,s),m)

    a,x=input_array((2,3,10))
    b,y=input_array((1,3,10))
    def cut(start,step=1):
        return lower_op(g,"slice",[x,-1,start,start+5*step,step],{},(2,3,5),"float32")
    for j in range(3):
        lo=cut(0,2 if j==1 else 1)
        hi=cut(4)
        z=lower_op(g,"cat",[[g.point("neg",hi),lo],-1],{},x.shape,"float32")
        op="sub" if j==1 else "add"
        g.outputs[f"mix{j}"]=g.point(op,g.point("mul",x,y),g.point("mul",z,y))
        segment=a[...,::2] if j==1 else a[...,:5]
        rotated=np.concatenate([-a[...,4:9],segment],axis=-1)
        refs.append(a*b+(-1 if j==1 else 1)*rotated*b)
        if j==2:
            g.outputs["split"]=z.view((6,10))
            refs.append(rotated)
    scale=g.constant(np.asarray(.75,dtype="float32"))
    for j,(width,axis) in enumerate([(1,-1),(17,-1),(32,-1),(33,-1),(64,-1),(65,-1),(7,1),(9,-1)]):
        data,v=input_array((2,3,width))
        mask,m=input_array((1,3,width))
        if width>1:
            mask[...,0]=-np.finfo("float32").max
        row=scale_add(v,scale,m)
        g.outputs[f"weights{j}"]=g.reduce("softmax",row,axis)
        scores=data*.75+mask
        ex=np.exp(scores-scores.max(axis=axis,keepdims=True))
        refs.append(ex/ex.sum(axis=axis,keepdims=True))
        if j==7:
            g.outputs["alias"]=row.view((6,width))
            refs.append(scores)
    ops=[op for op,*_ in lower(fuse(g)).calls]
    check(ops.count("indexed_point")==2 and ops.count("cat")==1 and ops.count("slice")==3,
          "private expressions and stride fallback")
    check(ops.count("scaled_softmax")==5 and ops.count("softmax")==3,"softmax guard")
    execute(g,samples,refs)
    print("PASS overlapping slices, stride fallback, shared tree, broadcast mask, softmax 1/17/32/33/64 and fallbacks")


if __name__=="__main__":
    indexing()
    trees()
