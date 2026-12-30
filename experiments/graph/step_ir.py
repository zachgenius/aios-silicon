"""One generated-token program. Analyze dataflow before assigning any addresses."""
from collections import Counter
from dataclasses import dataclass,replace

from ir import check,Graph
from sequence_ir import analyze
from sequence_metal import scan,metal


@dataclass(frozen=True)
class Unit:
    kind: str
    inputs: tuple
    outputs: tuple
    call: int = -1             # Index in the original single-step shader table
    shader: tuple = ()         # Otherwise (Metal source, thread count)


def collapse(g,links,parallel):
    regions,token,logits=analyze(g,links)
    columns=[r for r in regions if r.kind=="column"]
    writes={r.ops[-1]:r for r in columns}
    removed={j for r in columns for j in r.ops}
    units=[]
    for j,(op,args,y,_) in enumerate(g.calls):
        if j in writes:
            r=writes[j]
            # Only this program takes a real incoming bank. The prompt scan
            # starts from zero and must never be substituted for it.
            kernel=scan(g,r,1,None,False,parallel,feedback=True)
            units.append(Unit("column",(*r.inputs,r.old),(r.outputs[0],r.new),shader=kernel))
        elif j not in removed:
            units.append(Unit(op,args,(y,),call=j))
    return units,token,logits


def simplify(g,units):
    public={v.slot for v in g.outputs.values()}
    aliases={}
    result=[]
    for u in units:
        args=tuple(aliases[x.slot].view(x.shape) if x.slot in aliases else x for x in u.inputs)
        y=u.outputs[0]
        a=args[0]
        source=None
        if u.kind=="transpose":
            axes=g.attrs[y.slot]["axes"]
            if [j for j in axes if a.shape[j]!=1]==[j for j,n in enumerate(a.shape) if n!=1]:
                source=a
        elif u.kind=="select" and a.count==y.count:
            source=a
        elif u.kind=="select_scatter" and args[1].count==y.count:
            source=args[1]
        if source and y.slot not in public and source.slot not in g.constants:
            check(y.dtype==source.dtype and y.count==source.count,"invalid alias")
            aliases[y.slot]=source
        else:
            result.append(replace(u,inputs=args))
    # Retain every observable error, even on a dead value.
    needed=set(public)
    live=[]
    for u in reversed(result):
        if any(x.slot in needed for x in u.outputs) or (u.call>=0 and "err" in g.calls[u.call][3]):
            live.append(u)
            needed.update(x.slot for x in u.inputs)
    print("aliases",len(aliases),"unreachable",len(result)-len(live))
    return live[::-1]


def normalization(g,units,slots):
    # Recognize an L2 or RMS normalization by its edges and reduction axis.
    # Other readouts of the input x are allowed. Internal values cannot escape.
    use=Counter(v.slot for u in units for v in u.inputs)
    use.update(v.slot for v in g.outputs.values())
    def match(i):
        group=units[i:i+5]
        kinds=[u.kind for u in group]
        if kinds not in (["mul",op,"add","rsqrt","mul"] for op in ("sum","mean")):
            return
        sq,red,add,inv,scale=group
        x=sq.inputs[0]
        if not x.shape or x.shape[-1]<32 or x.shape[-1]%32:
            return
        n=x.shape[-1]
        z=red.outputs[0]
        eps=add.inputs[1]
        y=scale.outputs[0]
        if (any(use[u.outputs[0].slot]!=1 for u in group[:-1]) or
            any(slots[v.slot]["storage"]!="float32" for u in group for v in u.inputs) or
            sq.inputs!=(x,x) or red.inputs!=sq.outputs or sq.outputs[0].shape!=x.shape or
            z.shape!=x.shape[:-1]+(1,) or add.inputs[0]!=z or eps.count!=1 or
            add.outputs[0].shape!=z.shape or inv.inputs!=add.outputs or
            scale.inputs!=(x,inv.outputs[0]) or inv.outputs[0].shape!=z.shape or y.shape!=x.shape):
            return
        if red.kind=="mean":
            # The base IR emits mean without an axis attribute. Match the
            # canonical last-axis body as well as its shape.
            probe=Graph()
            probe.reduce("mean",sq.outputs[0],-1)
            if g.calls[red.call][3]!=probe.calls[0][3]:
                return
        elif g.attrs[z.slot]!={"axis":len(x.shape)-1}:
            return
        args=(x,eps)
        value="(p0[base+j]*scale)"
        count=5
        if i+5<len(units):
            final=units[i+5]
            if final.kind=="mul" and use[y.slot]==1 and y in final.inputs:
                w=final.inputs[1-final.inputs.index(y)]
                if (w.shape==(n,) and w.slot in g.constants and slots[w.slot]["storage"]=="float32"
                    and final.outputs[0].shape==x.shape):
                    args+= (w,)
                    count+=1
                    y=final.outputs[0]
                    value+="*p2[j]"
        divisor=f"/{n}.0f" if red.kind=="mean" else ""
        body=f"""
            uint row=i/32,lane=i%32,base=row*{n};float s=0;
            for(uint j=lane;j<{n};j+=32)s+=p0[base+j]*p0[base+j];
            float scale=1.0f/sqrt(simd_sum(s){divisor}+p1[0]);
            for(uint j=lane;j<{n};j+=32)p{len(args)}[base+j]={value};
        """
        return count,Unit("norm",args,(y,),shader=metal(["float"]*(len(args)+1),body,x.count//n*32))
    out=[]
    i=0
    while i<len(units):
        count,u=match(i) or (1,units[i])
        out.append(u)
        i+=count
    return out


def validate(g,units):
    ready={x.slot for x in g.inputs.values()}|set(g.constants)
    for u in units:
        check(all(x.slot in ready and x.size==g.values[x.slot].size and
              x.dtype==g.values[x.slot].dtype for x in u.inputs),"missing or changed input")
        check((u.call>=0)!=bool(u.shader) and len(u.inputs)+len(u.outputs)<=8,"kernel ABI")
        if u.call>=0:
            op,args,y,_=g.calls[u.call]
            check(op==u.kind and u.outputs==(y,) and len(u.inputs)==len(args) and
                  all((a.shape,a.dtype)==(b.shape,b.dtype) and
                      (a.slot==b.slot or {a.slot,b.slot}.isdisjoint(g.constants))
                      for a,b in zip(u.inputs,args)),"shader signature")
        for y in u.outputs:
            check(y.slot not in ready and y==g.values[y.slot],"multiple writers")
            ready.add(y.slot)
    check(all(v.slot in ready for v in g.outputs.values()),"missing output")
    check([u.call for u in units if u.kind=="linear"]==
          [j for j,c in enumerate(g.calls) if c[0]=="linear"],"projection coverage")
    check({u.call for u in units if u.call>=0}>={j for j,c in enumerate(g.calls) if "err" in c[3]},
          "missing error path")
