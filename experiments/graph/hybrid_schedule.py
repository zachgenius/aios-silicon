"""Derive the prompt program from logical tensor producers before address reuse."""
from collections import Counter
import json

from ir import check


def parents(g,roots,*,stop=()):
    needed = {v.slot for v in roots}
    selected = set()
    for i in reversed(range(len(g.calls))):
        op,args,y,_ = g.calls[i]
        if y.slot in needed and op not in stop:
            selected.add(i)
            needed.remove(y.slot)
            needed.update(x.slot for x in args)
    if not stop:
        check(needed<={v.slot for v in g.inputs.values()}|set(g.constants),"undefined dependency")
    return selected


def schedule(g,states,logits):
    # Keep observable error paths, even when their tensor result is dead.
    checks = [y for _,_,y,body in g.calls if "err" in body]
    check(states and len({v.slot for v in states})==len(states),"missing or duplicate state")
    keep = parents(g,[*states,*checks])
    produced = {g.calls[i][2].slot for i in keep}
    check(all(v.slot in produced for v in states),"unwritten state")
    # Profile a conservative subset of local state work. Trace non-scalar
    # updates back to the nearest linear maps, excluding indexed KV appends.
    writes = {y.slot:op for op,_,y,_ in g.calls}
    local = parents(g,[v for v in states if v.count>1 and writes[v.slot]!="index_copy"],
                    stop=("linear","embedding","index_copy"))
    groups = []
    for i,(op,_,out,_) in enumerate(g.calls):
        if op=="linear":
            group = 1 if out.slot==logits.slot else 2
        else:
            group = 3 if i in local else 4
        groups.append(group)
    return [i in keep for i in range(len(g.calls))],groups


def emit_schedule(root,g,links):
    states = [g.outputs["0/"+key] for key in links.values()]
    logits = next(v for k,v in g.outputs.items() if k[2:] not in links.values())
    keep,groups = schedule(g,states,logits)
    slots = json.loads((root/"memory.json").read_text())["slots"]
    private = {v.slot for v in states}|{g.inputs["0/"+key].slot for key in links}
    def overlaps(x,y):
        if x.slot in private or y.slot in private:
            return x.slot==y.slot
        a,b = (slots[v.slot] for v in (x,y))
        return a["offset"]<b["offset"]+b["bytes"] and b["offset"]<a["offset"]+a["bytes"]
    sizes = Counter()
    omitted = Counter()
    for flag,group,(op,args,y,_) in zip(keep,groups,g.calls,strict=True):
        check(not any(overlaps(x,y) for x in args),"cannot repeat aliased dispatch")
        if group in (1,2):
            sizes[flag] += slots[args[1].slot]["bytes"]
        if not flag:
            omitted[op] += 1
    print("state roots",len(states),"prompt dispatches",sum(keep),"of",len(keep),
          "groups",dict(Counter(groups)))
    print("projection operand bytes retained",sizes[True],"dropped",sizes[False],
          "dropped operators",dict(omitted))
    def array(name,values):
        return "constexpr unsigned "+name+"[]={"+",".join(map(str,map(int,values)))+"};"
    (root/"schedule.inc").write_text("\n".join([array("keepPrompt",keep),array("profileGroup",groups),
        f"constexpr unsigned promptCalls={sum(keep)};",
        "static_assert(size(keepPrompt)==size(calls) && size(profileGroup)==size(calls));"])+"\n")
