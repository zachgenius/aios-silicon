"""Verify input indexing through bounded views, singleton products and head replication."""
from dataclasses import dataclass, replace

from ir import check


@dataclass(frozen=True)
class Axis:
    # A broadcast can have the right extent while reading a constant index.
    # Give each original input dimension an independent symbolic name.
    size: str | int
    source: str | None = None


ONE = Axis(1)


@dataclass(frozen=True)
class View:
    axes: tuple
    fp32: bool = False
    placed: bool = False
    product: bool = False


def dim(i, rank):
    check(type(i) is int and -rank <= i < rank, "axis out of range")
    return i % rank


def broadcast(left, right):
    rank = max(len(left),len(right))
    a = (ONE,)*(rank-len(left))+left
    b = (ONE,)*(rank-len(right))+right
    out = []
    for x,y in zip(a,b,strict=True):
        check(x.size==1 or y.size==1 or x.size==y.size, "incompatible product axes")
        # The required Cartesian product has one independent read per dimension.
        check(not (x.source and y.source), "coupled input indices")
        out.append(x if x.source or y.size==1 else y)
    return tuple(out)


def multiply(left, right, matrix):
    for operand in (left,right):
        check(operand.fp32 and operand.placed and not operand.product, "product operands")
    a,b = left.axes,right.axes
    if matrix:
        check(min(len(a),len(b))>=2 and a[-1]==b[-2]==ONE, "non-singleton contraction")
        axes = broadcast(a[:-2],b[:-2])+(a[-2],b[-1])
    else:
        axes = broadcast(a,b)
    return View(axes,fp32=True,placed=True,product=True)


def index_axes(axes, key, full):
    keys = key.args if getattr(key,"op",None)=="sequence" else (key,)
    check(keys.count(Ellipsis)<=1 and all(k is None or k is Ellipsis or k==full for k in keys),
          "only full slices and new axes")
    missing = len(axes)-keys.count(full)
    check(missing>=0, "too many slice axes")
    if Ellipsis not in keys:
        keys += (Ellipsis,)
    result = []
    i = 0
    for k in keys:
        if k is None:
            result.append(ONE)
        else:
            count = missing if k is Ellipsis else 1
            result.extend(axes[i:i+count])
            i += count
    return tuple(result)


def view_axes(axes, op, args, full, extent):
    rank = len(axes)
    if op=="index":
        key, = args
        axes = index_axes(axes,key,full)
    elif op=="unsqueeze":
        i, = args
        i = dim(i,rank+1)
        axes = axes[:i]+(ONE,)+axes[i:]
    elif op=="transpose":
        i,j = (dim(a,rank) for a in args)
        order = list(range(rank))
        order[i],order[j] = order[j],order[i]
        axes = tuple(axes[k] for k in order)
    elif op=="permute":
        order = [dim(a,rank) for a in args]
        check(sorted(order)==list(range(rank)), "invalid permutation")
        axes = tuple(axes[i] for i in order)
    elif op=="expand":
        check(rank==len(args), "expand rank")
        expanded = []
        for axis,arg in zip(axes,args,strict=True):
            size = extent(arg)
            check(size in (-1,axis.size) or axis==ONE, "invalid expansion")
            expanded.append(axis if size==-1 else Axis(size,axis.source))
        axes = tuple(expanded)
    else:
        raise ValueError("unsupported axis transformation")
    check(len(axes)<=8, "product rank limit")
    return axes


def prove_product(expr, inputs, expected, *, device, fp32, full):
    """Each input declares its distinct index symbols and initial device placement."""
    leaves = [(node, View(tuple(Axis(s,s) for s in symbols),placed=placed))
              for node,symbols,placed in inputs]
    symbols = [axis.source for _,v in leaves for axis in v.axes]
    check(len(leaves)==2 and len(set(symbols))==len(symbols) and sorted(symbols)==sorted(expected),
          "independent input axes")
    fuel = 128

    def extent(arg):
        if type(arg) is int:
            check(arg in (-1,1), "unsupported expanded size")
            return arg
        check(getattr(arg,"op",None)=="index", "expected input extent")
        field,i = arg.args
        check(getattr(field,"op",None)=="field" and field.args[1]=="shape", "expected shape")
        for node,v in leaves:
            if node==field.args[0]:
                return v.axes[dim(i,len(v.axes))].size
        raise ValueError("unknown input extent")

    def infer(node):
        nonlocal fuel
        fuel -= 1
        check(fuel>=0 and hasattr(node,"op"), "invalid product expression or work limit")
        for leaf,v in leaves:
            if node==leaf:
                return v
        op = node.op
        base,*args = node.args
        kw = dict(node.options)
        check(op=="to" or not kw, "unexpected view options")
        check(op in ("float","to","index","unsqueeze","transpose","permute","expand",
                     "mul","matmul"), "unsupported product operation")
        v = infer(base)
        axes = v.axes
        if op=="float":
            check(not args, "float signature")
            return replace(v,fp32=True)
        if op=="to":
            check(set(kw)<={"dtype","device"} and len(args)<=1, "cast signature")
            if args:
                key = "dtype" if args[0]==fp32 else "device"
                check(key not in kw and (key=="device" or not kw), "ambiguous cast signature")
                kw[key] = args[0]
            check(kw and kw.get("dtype",fp32)==fp32 and kw.get("device",device)==device,
                  "unsupported cast")
            return replace(v,fp32=v.fp32 or "dtype" in kw,placed=v.placed or "device" in kw)
        if op in ("mul","matmul"):
            other, = args
            return multiply(v,infer(other),op=="matmul")
        axes = view_axes(axes,op,args,full,extent)
        return replace(v,axes=axes)

    result = infer(expr)
    check(result.product and result.axes==tuple(Axis(s,s) for s in expected),
          "product index mapping")


def prove_repeat(expr, tensor, copies, full, *, rank, axis):
    """Prove out[..., j, ...] reads in[..., j // copies, ...] in logical row order."""
    original = tuple(Axis(f"d{i}",f"d{i}") for i in range(rank))
    replica = Axis("copies")
    expected = original[:axis+1]+(replica,)+original[axis+1:]

    def extent(arg):
        if type(arg) is int:
            check(arg in (-1,1), "head extent literal")
            return arg
        if arg==copies:
            return replica.size
        check(getattr(arg,"op",None)=="index", "expected input dimension")
        shape,i = arg.args
        check(getattr(shape,"op",None)=="field" and shape.args==(tensor,"shape"), "input shape")
        return original[dim(i,rank)].size

    def axes_of(node, depth=0):
        if node==tensor:
            return original
        check(depth<64 and hasattr(node,"op") and not node.options, "invalid replication view")
        base,*args = node.args
        return view_axes(axes_of(base,depth+1),node.op,args,full,extent)

    check(hasattr(expr,"op"), "tensor replication")
    base,*args = expr.args
    kw = dict(expr.options)
    axes = axes_of(base)
    if expr.op=="repeat_interleave":
        check(len(args)<=2 and set(kw)<={"repeats","dim"}, "repeat arguments")
        for key,value in zip(("repeats","dim"),args):
            check(key not in kw, "duplicate repeat argument")
            kw[key] = value
        check(kw.get("repeats")==copies and dim(kw.get("dim"),len(axes))==axis,
              "repeat count or axis")
        axes = axes[:axis+1]+(replica,)+axes[axis+1:]
    elif expr.op=="flatten":
        check(not kw and len(args)==2 and
              [dim(i,len(axes)) for i in args]==[axis,axis+1], "flattened dimensions")
    else:
        check(expr.op=="reshape" and not kw and len(args)==rank, "expected one merge")
        # One inferred size follows from conservation of elements. The order
        # of the two factors in the size expression has no bearing on layout.
        check(args.count(-1)<=1, "multiple inferred sizes")
        for i,arg in enumerate(args):
            if arg==-1:
                continue
            if i==axis:
                check(getattr(arg,"op",None)=="mul" and
                      set(map(extent,arg.args))=={original[i].size,replica.size},
                      "merged extent")
            else:
                check(extent(arg)==original[i].size, "unmerged extent")
    # Immediately before merging, head must be the slow index. Reversing
    # these two axes instead gives j % heads and cycles through the bank.
    check(axes==expected, "replication index mapping")
