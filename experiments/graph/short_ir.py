"""Lift the optimized feedback graph back into a fresh prompt program."""
from collections import Counter
from dataclasses import replace
import json
import torch

from ir import check
from sequence_ir import analyze,Region
from step_chain import combine
from step_ir import collapse,simplify,normalization
from sequence_plan import capture,original
from tile_build import CONTROL


def lift(g,links,slots,helpers):
    original,token,logits=analyze(g,links)
    state={r.old.slot:r for r in original if r.old is not None}
    windows={r.ops[0]:r for r in state.values() if r.kind=="window"}
    slices={r.ops[1] for r in windows.values()}
    units,_,_=collapse(g,links,True)
    units=normalization(g,simplify(g,units),slots)
    # Do not inline a history read into a producer for just one row.
    units=combine(g,units,slots,helpers,protected=set(windows)|slices)
    counters=[r for r in state.values() if r.kind=="counter"]
    work=[]
    seen=set()
    for u in units:
        if u.call in slices:
            continue
        if u.kind=="column":
            old=u.inputs[-1]
            args=u.inputs[:-1]
        elif u.call in windows or u.kind in ("index_copy","increment"):
            old,*args=u.inputs
        else:
            work.append(u)
            continue
        r=state[old.slot]
        check(old==r.old and old.slot not in seen and
              (u.kind=="column" and r.kind=="column" and u.outputs==(r.outputs[0],r.new)
               or u.call==r.ops[0] and u.outputs==(g.calls[u.call][2],)),"state transition")
        seen.add(old.slot)
        check(tuple((x.shape,x.dtype) for x in args)==tuple((x.shape,x.dtype) for x in r.inputs),
              "transition ports")
        # Inputs now identify the producers after alias removal. Generate
        # the expression from the original region using those same port numbers.
        if r.kind!="counter":
            work.append(replace(r,inputs=tuple(args)))
    check(seen==set(state),"state coverage")

    # A result feeds every row if any later transition or checked read
    # observes it. Other values are needed only at the true final position.
    required=set()
    result=[]
    for u in reversed(work):
        effect=isinstance(u,Region)
        checked=not effect and u.call>=0 and "err" in g.calls[u.call][3]
        all_rows=effect or checked or any(y.slot in required for y in u.outputs)
        if all_rows:
            required.update(x.slot for x in u.inputs)
        if effect:
            result.append(u)
        else:
            kind="rows" if all_rows else "last"
            result.append(replace(u,kind=kind) if u.shader else
                          Region(kind,(u.call,),None,None,u.inputs,u.outputs))
    order=counters+result[::-1]
    verify_order(g,order,token,logits)
    print("lifted",dict(Counter(r.kind for r in order)),"multi-output",
          sum(len(r.outputs)>1 and r.kind in ("rows","last") for r in order))
    return order,token,logits,state


def verify_order(g,order,token,logits):
    ready=set(g.constants)|{token.slot}
    last=set()
    linear=[]
    for r in order:
        check(all(v.slot in ready for v in r.inputs),"unresolved prompt input")
        if r.kind!="last":
            check(not any(v.slot in last for v in r.inputs),"row depends on final position")
        for v in r.outputs:
            check(v.slot not in ready,"overwritten prompt value")
            ready.add(v.slot)
            if r.kind=="last":
                last.add(v.slot)
        if isinstance(r,Region):
            linear.extend(i for i in r.ops if g.calls[i][0]=="linear")
    check(linear==[i for i,c in enumerate(g.calls) if c[0]=="linear"],"projection order")
    check(logits.slot in last and order[-1].outputs==(logits,),"final scores")


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    g,links=capture(original())
    slots=json.loads((CONTROL/"memory.json").read_text())["slots"]
    order,token,logits,_=lift(g,links,slots,{})
    first=next(i for i,r in enumerate(order) if r.kind=="rows")
    for broken in (order+[order[0]],order[:-1],order[:first]+[replace(order[first],kind="last")]+order[first+1:]):
        try:
            verify_order(g,broken,token,logits)
        except ValueError as exc:
            print("rejected",exc)
            continue
        raise AssertionError("invalid sequence")
    print("PASS lifted state graph and invalid orders")


if __name__=="__main__":
    main()
