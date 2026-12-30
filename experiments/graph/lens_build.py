"""E355. Extract a common single-vector readout from the captured forward."""
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import torch
from transformers import StaticCache

from cache_links import discover
from emit import build
from hybrid_build import Forward
from hybrid_original import original,SOURCE
from hybrid_schedule import emit_schedule
from ir import check
from resident_build import bindings
from unroll import unroll

BASE = Path("build/capture")
CONTROL = Path((BASE/"hybrid-planned").read_text().strip())


def extract(g,links,plan):
    saved = {g.outputs["0/"+key].slot for key in links.values()}
    carry = {g.inputs["0/"+n].slot:g.outputs["0/"+k].slot for n,k in links.items()}
    public = [(i,v) for i,v in enumerate(g.outputs.values()) if v.slot not in saved]
    (_,logits),*hidden = public
    writers = {v.slot:i for i,(_,_,v,_) in enumerate(g.calls)}
    head,args,y,_ = g.calls[-1]
    check(head=="linear" and y.slot==logits.slot and len(args)==2 and
          args[0].slot==hidden[-1][1].slot and args[1].slot in g.constants,"terminal readout")
    width = args[0].count
    check(len(hidden)>=4 and all(v.count==width and v.dtype=="float32" for _,v in hidden),"hidden rows")
    # Locate the final residual using the same producer signature as
    # earlier exposed hidden rows. Require a single dynamic suffix input.
    def signature(call):
        op,xs,out,_ = call
        return op,tuple((a.count,a.dtype,a.slot in g.constants) for a in xs),out.count,out.dtype
    kinds = {signature(g.calls[writers[v.slot]]) for _,v in hidden[1:-1]}
    check(len(kinds)==1,"inconsistent residual producers")
    raw = max(i for i,c in enumerate(g.calls) if signature(c) in kinds)
    cuts = [writers[v.slot]+1 for _,v in hidden[:-1]]+[raw+1]
    check(all(a<b for a,b in zip(cuts,cuts[1:])) and cuts[-1]<len(g.calls),"cut order")
    source = g.calls[raw][2]
    layout = plan["slots"]
    live = {source.slot}
    masks = []
    for op,xs,out,_ in g.calls[raw+1:]:
        check(out.slot not in saved and all(x.slot in live or x.slot in g.constants for x in xs),
              "readout requires another input")
        live.add(out.slot)
        masks.append(sum(1<<k for k,x in enumerate(xs) if x.slot==source.slot))
        a = layout[out.slot]
        for _,v in hidden[:-1]:
            b = layout[v.slot]
            check(a["offset"]+a["bytes"]<=b["offset"] or b["offset"]+b["bytes"]<=a["offset"],
                  "readout overwrites hidden row")
    check(any(masks) and source.count==width and source.dtype=="float32","readout width")
    def weight(c):
        op,xs,_,_ = c
        return layout[xs[1].slot]["bytes"] if op=="linear" else 0
    fields,traffic,extra = [],[],[]
    for d,stop in enumerate(cuts):
        prior = {x.slot for _,xs,_,_ in g.calls[:stop] for x in xs if x.slot in carry}
        writes = {v.slot for _,_,v,_ in g.calls[:stop] if v.slot in saved}
        missing = {carry[k] for k in prior}-writes
        # A shared position counter can be observed before its owning
        # block. Carry its producer only if no omitted temporary is read.
        extra.append(sorted(writers[k] for k in missing))
        for index in extra[-1]:
            _,xs,v,_ = g.calls[index]
            check(index>=stop and v.slot in saved and
                  all(x.slot in prior or x.slot in g.constants for x in xs),"unclosed prefix")
            writes.add(v.slot)
        check({carry[k] for k in prior}<=writes,"truncated state reads without updates")
        if missing:
            print("additional private writes",d,extra[-1])
        fields.append(len(writes))
        traffic.append(sum(map(weight,g.calls[:stop]+g.calls[raw+1:])))
        print("depth",d,"prefix ops",stop,"state fields",len(writes),"logical linear B",traffic[-1])
    print("suffix",[op for op,_,_,_ in g.calls[raw+1:]],"rebindings",masks)
    return dict(cuts=cuts,extra=extra,rows=[i for i,_ in hidden],masks=masks,width=width,
                fields=fields,logical_bytes=traffic,logits=public[0][0])


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    model = original()
    cfg = model.config
    g,_,links,_ = discover(Forward(model),cfg,torch.tensor([[7]]),other=torch.tensor([[8]]),
        cache=StaticCache(config=cfg,max_cache_len=64),ordered=True,visible=cfg.num_hidden_layers+2)
    g = unroll(g,1,links)
    plan = json.loads((CONTROL/"memory.json").read_text())
    spec = extract(g,links,plan)
    stride,incoming,saved,locations = bindings(g,links,1)
    resident = (CONTROL/"resident.inc").read_text()
    for k,v in [("privateInput",incoming),("saved",saved),("locations",locations)]:
        text = json.dumps(v,separators=(",",":")).replace("[","{").replace("]","}")
        check(k in resident and "="+text+";" in resident,"bindings differ "+k)
    check(f"stride={stride};" in resident,"state stride")
    with tempfile.TemporaryDirectory(dir=BASE) as d:
        root = Path(d)/"image"
        build(g,root,SOURCE,archive=True,resident_replay=True)
        emit_schedule(root,g,links)
        for f in [root/"graph.inc",root/"memory.json",root/"schedule.inc",*root.glob("*.metallib")]:
            check(f.read_bytes()==(CONTROL/f.name).read_bytes(),"control differs "+f.name)
    dest = Path(tempfile.mkdtemp(dir=BASE,prefix="lens-")).resolve()
    for f in CONTROL.iterdir():
        if f.suffix in (".inc",".bin",".json",".archive",".metallib"):
            (dest/f.name).symlink_to(f.resolve())
    code = "".join("constexpr unsigned "+k+"[]={"+",".join(map(str,spec[k]))+"};\n"
                   for k in ("cuts","rows","masks"))
    extra = [i for group in spec["extra"] for i in group]
    starts = [sum(map(len,spec["extra"][:j])) for j in range(len(spec["cuts"])+1)]
    for k,v in [("extra",extra or [0]),("starts",starts)]:
        code += "constexpr unsigned "+k+"[]={"+",".join(map(str,v))+"};\n"
    code += f"constexpr unsigned logitIndex={spec['logits']},width={spec['width']};\n"
    (dest/"lens.inc").write_text(code)
    spec["header"] = sha256(code.encode()).hexdigest()
    (dest/"lens.json").write_text(json.dumps(spec,indent=2)+"\n")
    (BASE/"lens-image").write_text(str(dest)+"\n")
    print("PASS matched original weights, graph, private bindings, libraries and schedule",dest,spec["header"])


if __name__=="__main__":
    main()
