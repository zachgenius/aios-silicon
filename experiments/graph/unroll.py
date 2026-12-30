"""Bounded repetition with explicit input/output links and one shared constant image."""
from ir import Graph,check


def unroll(g,count,links):
    check(type(count) is int and 1<=count<=64 and 0<len(g.calls)*count<=8192,"step budget")
    check(links and set(links)<=set(g.inputs) and set(links.values())<=set(g.outputs),"link names")
    for name,key in links.items():
        a,b = g.inputs[name],g.outputs[key]
        check(a.shape==b.shape and a.dtype==b.dtype,"state layout")
    result = Graph()
    const = {key:result.constant(data) for key,data in g.constants.items()}
    previous = {}
    for t in range(count):
        slots = const.copy()
        for name,x in g.inputs.items():
            if t and name in links:
                slots[x.slot] = previous[links[name]]
            else:
                slots[x.slot] = result.input(f"{t}/{name}",x.shape,x.dtype)

        def resolve(x):
            return slots[x.slot].view(x.shape)

        for op,args,y,body in g.calls:
            slots[y.slot] = result.emit(op,[resolve(x) for x in args],y.shape,body,y.dtype,
                                        **g.attrs.get(y.slot,{}))
        previous = {key:resolve(y) for key,y in g.outputs.items()}
        # Retain every state for conformance checks, only read out after the final step.
        result.outputs.update({f"{t}/{key}":y for key,y in previous.items()})
    return result
