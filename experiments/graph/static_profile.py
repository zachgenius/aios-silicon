"""Static dispatch and logical output counts. No inference timing."""
from collections import Counter
import torch
from compiler import import_graph
from optimize import fuse
from step import prompt_graph
from test_graph import CASES,examples
from state import transition
from ir import check


def profile(g,context=16,width=1):
    pairs=transition(g,context,width) if context else {}
    calls=Counter()
    writes=Counter()
    for op,args,out,_ in g.calls:
        calls[op]+=1
        # Cache appends only write the supplied rows, not the entire state.
        writes[op]+=args[2].size if out.slot in pairs else out.size
    return dict(dispatches=len(g.calls),logical_bytes=sum(writes.values()),
                calls=dict(sorted(calls.items())),writes=dict(writes.most_common()))


@torch.no_grad()
def inspect(name):
    path,task=CASES[name]
    seed=examples(name)[0]["input_ids"][:,:1]
    graph,model=import_graph(path,dict(input_ids=seed),task,16)
    prompt=prompt_graph(model,dict(input_ids=torch.from_numpy(seed)),16,5)
    for width,g in [(1,graph),(5,prompt)]:
        p=profile(fuse(g),16,width)
        check(sum(p["calls"].values())==p["dispatches"],"count")
        print(name,width,p,flush=True)


if __name__=="__main__":
    for name in ("quantized","decoder"):
        inspect(name)
