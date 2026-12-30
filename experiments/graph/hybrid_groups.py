"""E340. Find candidate multi-position dispatches without changing a recurrence."""
from collections import Counter
from pathlib import Path
import json
import tempfile

import torch
from transformers import StaticCache
from cache_links import discover
from hybrid_build import Forward, seeded
from hybrid_original import original
from hybrid_schedule import schedule, emit_schedule
from ir import Graph, check
from memory import padded
from unroll import unroll


def components(edges):
    """Strongly connected components in dependency order. Iterative Kosaraju."""
    seen,finish = set(),[]
    reverse = {v:set() for v in edges}
    for u,vs in edges.items():
        for v in vs:
            reverse[v].add(u)
    for u in edges:
        stack = [(u,False)]
        while stack:
            v,done = stack.pop()
            if done:
                finish.append(v)
            elif v not in seen:
                seen.add(v)
                stack.append((v,True))
                stack.extend((w,False) for w in sorted(edges[v],reverse=True) if w not in seen)
    seen.clear()
    for u in reversed(finish):
        if u in seen:
            continue
        group,stack = [],[u]
        while stack:
            v = stack.pop()
            if v not in seen:
                seen.add(v)
                group.append(v)
                stack.extend(reverse[v])
        yield sorted(group)


def groups(g,carry,keep):
    # Add one-step feedback edges to the within-position DAG. A cycle
    # requires ordered execution within that component across positions.
    writers = {y.slot:i for i,(_,_,y,_) in enumerate(g.calls)}
    edges = {i:set() for i,flag in enumerate(keep) if flag}
    for i in edges:
        for x in g.calls[i][1]:
            slot = carry.get(x.slot,x.slot)
            if slot in writers:
                edges[writers[slot]].add(i)
    blocks = list(components(edges))
    eligible = {b[0] for b in blocks if len(b)==1 and b[0] not in edges[b[0]]}
    return blocks,eligible


def verify(g,carry,keep,order,width,grouped=frozenset()):
    """Independently replay producer identities and inclusive live tensor sizes."""
    check(len(order)<=8192 and len(order)==len(set(order)) and
          set(order)=={(t,i) for i,v in enumerate(keep) if v for t in range(width)},"coverage")
    live = {}
    for name,x in g.inputs.items():
        for t in range(1 if x.slot in carry else width):
            live[t,x.slot] = [-1,-1,padded(x.size)]
    # All rows in a combined dispatch read and write at the same time.
    # A previous row's operands stay live until the entire dispatch ends.
    j = -1
    for index,(t,i) in enumerate(order):
        if i not in grouped or not t:
            j += 1
        else:
            check(index>0 and order[index-1]==(t-1,i),"non-contiguous group")
        _,args,y,_ = g.calls[i]
        for x in args:
            if x.slot in g.constants:
                continue
            key = (t-1,carry[x.slot]) if t and x.slot in carry else (t,x.slot)
            check(key in live and live[key][0]<j,"read before producer")
            live[key][1] = j
        live[t,y.slot] = [j,j,padded(y.size)]
    check(j+1==len(order)-(width-1)*len(grouped),"dispatch coverage")
    for slot in carry.values():
        live[width-1,slot][1] = j+1
    events = Counter()
    for start,end,n in live.values():
        events[start] += n
        events[end+1] -= n
    size = peak = 0
    for j in sorted(events):
        size += events[j]
        peak = max(peak,size)
    check(size==0,"lifetime accounting")
    return peak


def test():
    g = Graph()
    x = g.input("x",(2,),"float32")
    h = g.input("h",(2,),"float32")
    y = g.point("add",x,h)
    z = g.point("mul",y,x)
    g.point("sub",y,x)
    carry = {h.slot:z.slot}
    keep = [True]*3
    blocks,free = groups(g,carry,keep)
    check(blocks==[[0,1],[2]] and free=={2},"cycle")
    check(groups(g,{h.slot:y.slot},keep)[1]=={1,2},"self edge")
    try:
        verify(g,carry,keep,[(t,i) for i in range(3) for t in range(4)],4)
    except ValueError as e:
        check(str(e)=="read before producer","wrong rejection")
    else:
        raise ValueError("accepted false independence")
    try:
        verify(g,{h.slot:y.slot},keep,[(t,i) for i in range(3) for t in range(4)],4,{0})
    except ValueError as e:
        check(str(e)=="read before producer","wrong parallel rejection")
    else:
        raise ValueError("accepted intra-dispatch feedback")
    print("PASS shared consumer, self edge, intra-dispatch and invalid vectorization")


@torch.no_grad()
def analyze(model,root=None):
    cfg = model.config
    g,_,links,_ = discover(Forward(model),cfg,torch.tensor([[7]]),other=torch.tensor([[8]]),
        cache=StaticCache(config=cfg,max_cache_len=64),ordered=True,visible=cfg.num_hidden_layers+2)
    carry = {g.inputs[n].slot:g.outputs[key].slot for n,key in links.items()}
    scores = next(v for k,v in g.outputs.items() if k not in links.values())
    keep,_ = schedule(g,[g.outputs[key] for key in links.values()],scores)
    blocks,free = groups(g,carry,keep)
    selected = [i for i,v in enumerate(keep) if v]
    matrices = {i for i in selected if g.calls[i][0]=="linear"}
    print(type(model).__name__,"prompt",len(selected),"eligible",len(free),"ordered",len(selected)-len(free),
          "serial components",len(blocks)-len(free),"eligible linear",len(free&matrices),"of",len(matrices))
    if root:
        # Confirm this recapture's slice matches the measured image. unroll
        # moves the constants ahead of inputs, so read the new slot IDs.
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            (tmp/"memory.json").symlink_to(root/"memory.json")
            program = unroll(g,1,links)
            emit_schedule(tmp,program,links)
            check((tmp/"schedule.inc").read_bytes()==(root/"schedule.inc").read_bytes(),"plan drift")
            slots = json.loads((root/"memory.json").read_text())["slots"]
            sizes = {i:slots[program.calls[i][1][1].slot]["bytes"] for i in matrices}
            print("eligible projection bytes",sum(sizes[i] for i in free&matrices),"of",sum(sizes.values()))
    print("ordered ops",dict(Counter(g.calls[i][0] for i in selected if i not in free)))
    for width in (2,4):
        serial = [(t,i) for t in range(width) for i in selected]
        order = [(t,i) for b in blocks for t in range(width) for i in b]
        a = verify(g,carry,keep,serial,width)
        b = verify(g,carry,keep,order,width,free)
        count = len(serial)-(width-1)*len(free)
        print("width",width,"dispatches if grouped",count,"vs",len(serial),
              "padded peak bytes serial",a,"grouped",b)


if __name__=="__main__":
    torch.set_num_threads(4)
    test()
    analyze(seeded())
    analyze(original(),Path(Path("build/capture/hybrid-planned").read_text().strip()))
    print("PASS structural dependency and liveness checks only, no grouped kernel timing")
