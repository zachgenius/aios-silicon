"""E367. Capture a checkpoint prediction step with two external inputs."""
from collections import Counter
import json
from pathlib import Path
import tempfile

import torch
from transformers import StaticCache

from cache_links import discover
from emit import build
from hybrid_original import SOURCE,original
from ir import check
from lens_mtp import load_head
from resident_build import link
from unroll import unroll

BASE = Path("build/capture")
CAP = 64


class Predict(torch.nn.Module):
    """Call the upstream prediction layer at the next unfilled cache position."""
    def __init__(self,model,layer,rotary):
        super().__init__()
        self.embedding = model.get_input_embeddings()
        self.layer = layer
        self.rotary = rotary
        self.index = layer.self_attn.layer_idx

    def forward(self,hidden,cache,token,**kw):
        pos = (torch.arange(1)+cache.layers[self.index].get_seq_length()).view(1,1)
        visible = torch.arange(CAP)<=pos
        mask = torch.where(visible,0.,torch.finfo(hidden.dtype).min).view(1,1,1,CAP)
        return self.layer(hidden_states=hidden,token_embeddings=self.embedding(token),
                          position_ids=pos,position_embeddings=self.rotary(hidden,pos),
                          attention_mask=mask,cache=cache)


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    model = original()
    cfg = model.config
    layer,rotary = load_head(model)
    module = Predict(model,layer,rotary).eval()
    x = torch.linspace(-1,1,cfg.hidden_size).view(1,1,-1)
    g,paths,links,_ = discover(module,cfg,x,cache=StaticCache(config=cfg,max_cache_len=CAP),
                               extra={"token":torch.tensor([[7]])})
    print("native step",len(g.calls),Counter(op for op,*_ in g.calls))
    graph = unroll(g,1,links)
    root = Path(tempfile.mkdtemp(dir=BASE,prefix="mtp-")).resolve()/"image"
    build(graph,root,SOURCE,archive=True,resident_replay=True)
    spec = link(root,graph,links,1)
    print("inputs",spec["inputs"],"outputs",spec["outputs"])
    check([v["dtype"] for v in spec["inputs"]]==["float32","int64"],"input roles")
    # Mark external reads by slot identity. Temporary offsets can be reused.
    ids = {graph.inputs["0/"+name].slot:i for i,name in enumerate(("hidden","token"),1)}
    rows = []
    for op,args,y,_ in graph.calls:
        rows.append([ids.get(v.slot,0) for v in args]+[0]*(4-len(args)))
    check(set(sum(rows,[]))=={0,1,2},"external coverage")
    (root/"mtp.inc").write_text("constexpr unsigned external[][4]={"+
        ",".join("{"+",".join(map(str,v))+"}" for v in rows)+"};\n")
    (root/"paths.json").write_text(json.dumps({links[k]:v for k,v in paths.items()}))
    (BASE/"mtp-image").write_text(str(root)+"\n")
    print("PASS",root)


if __name__=="__main__":
    main()
