"""Inline bounded element reads across pure regions. Keep externally visible results."""
from collections import Counter
from hashlib import sha256
import re

from ir import check
from sequence_metal import metal
from step_ir import Unit,validate
from step_plan import programs
from step_build import main as build


def eligible(g,u,slots):
    if u.call<0 or u.kind not in {
            "silu","sigmoid","softplus","exp","add","sub","mul","div","neg",
            "cat","split","slice","select","transpose","expand","conv1d",
            "slice_scatter","select_scatter","cos","sin"}:
        return False
    return ("err" not in g.calls[u.call][3] and
            all(slots[x.slot]["storage"]=="float32" for x in u.inputs+u.outputs))


def defer(g,units,slots,protected):
    # Delay pure maps until the first consuming operation. A public state
    # write keeps its original deadline even if it has no internal users.
    pending={}
    order=[]
    public={v.slot for v in g.outputs.values()}
    def flush(u):
        for v in u.inputs:
            if v.slot in pending:
                flush(pending.pop(v.slot))
        order.append(u)
    for u in units:
        y=u.outputs[0]
        if u.call not in protected and eligible(g,u,slots) and y.slot not in public:
            pending[y.slot]=u
        else:
            flush(u)
    check(not pending and len(order)==len(units),"incomplete schedule")
    validate(g,order)
    return order


def ports(block,total):
    internal=Counter(x.slot for u in block for x in u.inputs)
    written={y.slot for u in block for y in u.outputs}
    sources={}
    outputs=[]
    for u in block:
        for x in u.inputs:
            if x.slot not in written:
                sources.setdefault(x.slot,x)
        for y in u.outputs:
            if total[y.slot]>internal[y.slot]:
                outputs.append(y)
    return tuple(sources.values()),tuple(outputs)


def fuse(g,block,inputs,outputs,helpers):
    # The original lowering emits one store to o[i] on each path. Turn
    # those stores into returns and internal reads into flat-index calls.
    # A fan-out may recompute a cheap expression. Only required results
    # are materialized, with disjoint output ranges in the same grid.
    params="".join(f",device float* p{j}" for j in range(len(inputs)))
    args="".join(f",p{j}" for j in range(len(inputs)))
    reads={v.slot:f"p{j}[{{}}]" for j,v in enumerate(inputs)}
    for u in block:
        body=g.calls[u.call][3]
        check("o[i]=" in body and ("return" not in body or u.kind=="cat"),"element form")
        if u.kind=="cat":
            body=body.replace("return;","")+"return 0.f;"
        body=body.replace("o[i]=","return ")
        def address(match):
            v=u.inputs["abcd".index(match[1])]
            return reads[v.slot].format(match[2])
        body=re.sub(r"\b([abcd])\[([^\[\]]+)\]",address,body)
        check(not re.search(r"\b[abcdo]\[",body),"unresolved operand")
        # Preserve the original contraction boundary between elementary calls.
        fn="(uint i"+params+"){\n#pragma clang fp contract(off)\n"+body+"}\n"
        name="elem_"+sha256(fn.encode()).hexdigest()[:20]
        check(helpers.setdefault(name,fn)==fn,"helper collision")
        reads[u.outputs[0].slot]=name+"({}"+args+")"
    code=[]
    start=0
    for j,v in enumerate(outputs,len(inputs)):
        val=reads[v.slot].format(f"i-{start}u")
        start+=v.count
        code.append(f"if(i<{start}u){{p{j}[i-{start-v.count}u]={val};return;}}")
    shader=metal(["float"]*(len(inputs)+len(outputs)),"".join(code),start)
    return Unit("chain",inputs,outputs,shader=shader)


def combine(g,units,slots,helpers,*,protected=()):
    order=defer(g,units,slots,protected)
    total=Counter(x.slot for u in order for x in u.inputs)
    total.update(x.slot for x in g.outputs.values())
    result=[]
    widths=Counter()
    i=0
    while i<len(order):
        end=i
        while end<min(i+16,len(order)) and order[end].call not in protected and eligible(g,order[end],slots):
            end+=1
        for j in range(end,i+1,-1):
            block=order[i:j]
            inputs,outputs=ports(block,total)
            if not outputs or len(inputs)+len(outputs)>8:
                continue
            result.append(fuse(g,block,inputs,outputs,helpers))
            widths[len(block)]+=1
            i=j
            break
        else:
            result.append(order[i])
            i+=1
    print("combined regions by length",dict(widths),"element functions",len(helpers))
    validate(g,result)
    return result


def chains(g,links,slots,helpers):
    for key,units,token,logits in programs(g,links,slots):
        if key=="merged":
            units=combine(g,units,slots,helpers)
            print("operators",dict(Counter(u.kind for u in units)))
            yield "chain",units,token,logits


if __name__=="__main__":
    build(chains,"step-chain")
