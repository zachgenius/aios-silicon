"""Sequence IR for a fresh prompt. Recognize effects from identified cache edges."""
from collections import Counter, defaultdict
from dataclasses import dataclass

from hybrid_groups import groups
from hybrid_schedule import schedule
from ir import check


@dataclass(frozen=True)
class Region:
    kind: str
    ops: tuple
    old: object
    new: object
    inputs: tuple
    outputs: tuple


def column(g,block,old,new,users):
    # Partition by the last dimension. A column owns a vector over K.
    # Only pointwise operations and reductions over K can be internal.
    check(len(old.shape)==4 and old.dtype=="float32","column state rank")
    b,h,k,d=old.shape
    check(b==1 and 1<k<=128 and d>1,"column extent")
    vector=(b,h,d)
    # Include a sole output reduction that reads the updated state.
    check(len(users[new.slot])==1,"shared state readout")
    read,=users[new.slot]
    tmp=g.calls[read][2]
    check(len(users[tmp.slot])==1,"shared column readout")
    end,=users[tmp.slot]
    ops=(*block,read,end)
    check(g.calls[read][0]=="mul" and g.calls[read][1][0]==new and
          g.calls[read][1][1].slot not in {g.calls[i][2].slot for i in block} and
          g.calls[read][1][1].slot!=old.slot and g.calls[end][0]=="sum" and
          g.calls[end][2].shape==vector,"column readout")
    inside={old.slot:old}
    sources={}
    for i in ops:
        op,args,y,_=g.calls[i]
        attrs=g.attrs.get(y.slot,{})
        check(y.dtype=="float32" and y.shape in (old.shape,vector),"column output")
        if op=="sum":
            check(len(args)==1 and args[0].shape==old.shape and y.shape==vector and
                  attrs=={"axis":2},"column reduction axis")
        else:
            check(op in ("mul","add","sub") and len(args)==2 and attrs=={"point":True},
                  "column operation")
        for x in args:
            check(x.dtype=="float32" and x.shape[:2]==(b,h),"column operand")
            if x.slot in inside:
                src=inside[x.slot]
                check(x.shape==src.shape or (src.shape==vector and x.shape==(b,h,1,d)),
                      "column view")
            else:
                check(x.slot not in g.constants and x.shape in
                      ((b,h,1,1),(b,h,k,1),(b,h,1,d),vector,(b,h,1)),"column broadcast")
                check(sources.setdefault(x.slot,x)==x,"changed column input view")
        check(y.slot!=new.slot or y==new,"state view")
        if i!=end:
            check(set(users[y.slot])<=set(ops),"external column use")
        inside[y.slot]=y
    check(old.slot not in sources and len(sources)<=6 and new.slot in inside,
          "column binding count")
    return Region("column",ops,old,new,tuple(sources.values()),(g.calls[end][2],))


def analyze(g,links):
    edges={g.inputs["0/"+n].slot:g.outputs["0/"+key].slot for n,key in links.items()}
    check(len(edges)==len(links)==len(set(edges.values())),"state alias")
    states=[g.values[x] for x in edges.values()]
    logits=next(y for y in g.outputs.values() if y.slot not in edges.values())
    keep,_=schedule(g,states,logits)
    users=defaultdict(list)
    for i,(_,args,_,_) in enumerate(g.calls):
        for v in args:
            users[v.slot].append(i)
    blocks,free=groups(g,edges,[True]*len(g.calls))
    regions=[]
    for block in blocks:
        if block[0] in free:
            continue
        ops=tuple(block)
        old,={x for i in ops for x in g.calls[i][1] if x.slot in edges}
        new=g.values[edges[old.slot]]
        check(g.values[old.slot]==old and g.calls[ops[-1]][2]==new and
              old.shape==new.shape and old.dtype==new.dtype,"state ownership")
        op,args,out,_=g.calls[ops[0]]
        check(all(keep[i] for i in ops),"pruned state")
        if op=="increment":
            check(len(ops)==1 and args==(old,) and old.shape==() and old.dtype=="int64",
                  "counter shape")
            r=Region("counter",ops,old,new,(),(old,new))
        elif op=="index_copy":
            check(len(ops)==1 and len(args)==3 and args[0]==old and args[1].shape==(1,) and
                  len(old.shape)==4 and old.dtype=="float32" and args[1].dtype=="int64" and
                  args[2].shape==(*old.shape[:2],1,old.shape[-1]) and args[2].dtype==old.dtype,
                  "indexed cache layout")
            r=Region("indexed",ops,old,new,args[1:],(new,))
        elif op=="cat":
            check(len(ops)==2 and len(args)==2 and args[0]==old and old.dtype=="float32" and
                  len(old.shape)==3 and args[1].shape==(*old.shape[:2],1) and
                  out.shape==(*old.shape[:2],old.shape[2]+1) and g.attrs[out.slot]=={"axis":2} and
                  g.calls[ops[1]][:2]==("slice",(out,)) and
                  g.attrs[new.slot]=={"axis":2,"start":1,"step":1} and not users[new.slot],
                  "shifted window")
            r=Region("window",ops,old,new,args[1:],(out,))
        else:
            r=column(g,ops,old,new,users)
        check(r.kind=="counter" or set(users[old.slot])<=set(ops),"escaped state")
        regions.append(r)
    check({r.old.slot for r in regions}==set(edges) and len(regions)==len(edges),
          "incomplete state coverage")
    # Schedule each region only when its last external input is ready. A query
    # may be computed after the state write but before its sole consumer.
    claimed={i for r in regions for i in r.ops}
    check(len(claimed)==sum(len(r.ops) for r in regions),"overlapping region")
    work=regions+[Region("rows" if keep[i] else "last",(i,),None,None,args,(out,))
                  for i,(_,args,out,_) in enumerate(g.calls) if i not in claimed]
    token,=[x for x in g.inputs.values() if x.slot not in edges]
    check(token.dtype=="int64" and token.count==1 and logits.dtype=="float32","text signature")
    available=set(g.constants)|{token.slot}
    order=[]
    last=set()
    for r in sorted(work,key=lambda z:max(z.ops)):
        # Early position users of the incoming counter can precede its write.
        if r.kind=="counter":
            order.append(r)
            available.update(v.slot for v in r.outputs)
    for r in sorted(work,key=lambda z:max(z.ops)):
        if r.kind=="counter":
            continue
        check(all(v.slot in available for v in r.inputs),"sequence dependency")
        check(r.kind=="last" or not any(v.slot in last for v in r.inputs),"row from last")
        check(not any(v.slot in available for v in r.outputs),"sequence alias")
        if r.kind=="last":
            last.update(v.slot for v in r.outputs)
        available.update(v.slot for v in r.outputs)
        order.append(r)
    check(logits.slot in last,"final vocabulary")
    return order,token,logits


def report(g,links):
    order,_,_=analyze(g,links)
    print("sequence regions",dict(Counter(r.kind for r in order)))
    columns=[r for r in order if r.kind=="column"]
    check(columns,"no column recurrences")
    for r in columns[:1]:
        print("column state",r.old.shape,"ops",[g.calls[i][0] for i in r.ops])
    writes=sum(sum(g.calls[i][2].size for i in r.ops if g.calls[i][2].shape==r.old.shape)
               for r in columns)
    for width in (32,64):
        print("rows",width,"state-shaped outputs before",width*writes,
              "after",2*sum(r.old.size for r in columns),
              "unfused commands",len(order)+sum(width*len(r.ops)-1 for r in columns)+3,
              "fused commands",len(order)+3)
    return order
