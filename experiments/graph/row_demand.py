"""E313. Count structurally reusable and undemanded dense rows before writing a new backend."""
from collections import Counter
from pathlib import Path
import json
from binding import capture
from indexed import lower
from ir import check
from optimize import fuse
from state import transition
from window_plan import pattern


def classify(g):
    """Return input provenance per slot and ancestors of every retained cache output."""
    tags = {slot:frozenset() for slot in g.constants}
    tags.update({v.slot:frozenset([name]) for name,v in g.inputs.items()})
    for _,args,out,_ in g.calls:
        check(out.slot not in tags and all(v.slot in tags for v in args),"graph order")
        tags[out.slot] = frozenset().union(*(tags[v.slot] for v in args))
    logits,*state = g.outputs.values()
    needed = {v.slot for v in state}
    live = needed | {logits.slot}
    for _,args,out,_ in reversed(g.calls):
        for roots in (needed,live):
            if out.slot in roots:
                roots.update(v.slot for v in args)
    return tags,needed,live


def analyze(raw,width):
    # Validate the existing compiler's causal contract before interpreting the state outputs.
    g = fuse(raw)
    pattern(g,width)
    g = lower(g,window=True)
    transition(g,g.inputs["mask"].shape[-1],width,window=True)
    tags,needed,live = classify(g)
    last = max(i for i,c in enumerate(g.calls) if c[0]=="index_copy")
    rows = []
    for i,(op,args,out,_) in enumerate(g.calls):
        if op!="linear":
            continue
        x,w = args[:2]
        check(len(w.shape)==2 and w.slot in g.constants and x.shape[-1]==w.shape[1]
              and out.shape[-1]==w.shape[0] and x.count//w.shape[1]==out.count//w.shape[0],
              "projection geometry")
        count = out.count//w.shape[0]
        head = out.slot==next(iter(g.outputs.values())).slot
        check(count==(1 if head else width) and out.slot in live, "row or output contract")
        rows.append((i,w.shape,out.slot in needed,tags[out.slot]=={"input_ids"},i<last,head))
    check(sum(r[-1] for r in rows)==1 and rows[-1][-1], "final projection")
    return rows


def estimate(rows,n,tile,distinct):
    check(n>=tile and n%tile==0 and 1<=distinct<=n,"workload")
    costs = Counter()
    for _,(cols,k),cache,token_only,early,head in rows:
        if head:
            continue
        # bound.mm already stops after the last append on every non-final tile.
        check(not cache or early,"cache after stop")
        scheduled = n if early else tile
        demanded = n if cache else 1
        reusable = demanded-distinct if token_only and cache else 0
        work = 2*cols*k
        costs["scheduled"] += work*scheduled
        costs["unused"] += work*(scheduled-demanded)
        costs["repeated"] += work*reusable
        costs["retained"] += work*(demanded-reusable)
    check(costs["scheduled"]==costs["unused"]+costs["repeated"]+costs["retained"]
          and costs["retained"]>0,"accounting")
    return costs


def main():
    from test_binding import inputs
    from test_window import prompt,record
    from hashlib import sha256
    for name,source,task,width in inputs():
        if name=="decoder":
            width = 512
        step,pre,limit = capture(source,task,width)
        a,b = analyze(step,1),analyze(pre,width)
        check([r[1:] for r in a]==[r[1:] for r in b],"step and prompt disagree")
        print(name,"prompt products excluding vocabulary",len(b)-1,
              "needed for KV",sum(r[2] for r in b),"token-only",sum(r[3] for r in b))
        if name=="decoder":
            path = Path(Path("build/isa/wide").read_text().strip())
            meta = json.loads((path/"manifest.json").read_text())
            check(sha256((path/"window").read_bytes()).hexdigest()==meta["binding"]["worker"]==
                  "3f141618a6bac419de2b1ff18952c444db18deeb5efad79b5d4eff8aeba4cadc","E311 binary")
            dense = meta["prefill"]["dense"]
            check([(p["call"],(p["cols"],p["k"]),p["rows"]) for p in dense]==
                  [(i,shape,width) for i,shape,*_ in b[:-1]],"E311 projection list")
            ids = prompt(4096)
            fixture = sha256(record(ids,32)).hexdigest()
            check(fixture=="7eee498a35906b5b240de7bd7b2472d9e7ba8ebbc23da058e1f8e4f6b8880db0","fixture")
            print("matched E311",fixture)
            scenarios = [(len(ids),len(set(ids))),(len(ids),1)]
        else:
            scenarios = [(width,width),(width,1)]
        for n,distinct in scenarios:
            check(n<=limit,"positions")
            costs = estimate(b,n,width,distinct)
            print(name,"positions",n,"distinct",distinct,"dense FLOP",dict(costs),
                  "eliminated %",round(100*(1-costs["retained"]/costs["scheduled"]),4),
                  "work ratio",round(costs["scheduled"]/costs["retained"],5))
    print("PASS demand, provenance, projected dense work and cross-graph checks")


if __name__=="__main__":
    main()
