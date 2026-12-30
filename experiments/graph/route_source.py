"""E325. Checkpoint fixture for an installed decoder layer. No block equations."""
import collections
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import torch
from transformers.models.qwen4_moe import modeling_qwen4_moe as source
from ir import check


class State:
    """Expose the cache protocol as functional tensor inputs and outputs."""
    def __init__(self,history,memory):
        self.history = history.clone()
        self.memory = memory

    def get_conv_state(self,layer_idx,state_idx=0):
        assert layer_idx==state_idx==0
        return self.history

    def get_recurrent_state(self,layer_idx,state_idx=0):
        assert layer_idx==state_idx==0
        return self.memory

    def is_recording_past(self,layer_idx):
        return False

    def increase_count(self,layer_idx,state_idx):
        assert layer_idx==state_idx==0

    def update_recurrent_state(self,state,layer_idx):
        assert layer_idx==0
        self.memory = state


class Step(torch.nn.Module):
    def __init__(self,layer):
        super().__init__()
        self.layer = layer

    def forward(self,hidden,history,memory):
        cache = State(history,memory)
        y = self.layer(hidden,position_embeddings=None,cache=cache)
        return y,cache.history,cache.memory


def original_layer():
    import transformers
    sys.path.append(str(Path("experiments/aot").resolve()))
    import block
    torch.set_num_threads(4)
    fingerprint = hashlib.sha256(Path(source.__file__).read_bytes()).hexdigest()
    print("capture",torch.__version__,transformers.__version__,fingerprint)
    check(fingerprint=="6e0bac4c340c90ece8ecfceb5e7ce461266c76c5ea762546377bbf83dee0d9ce","source drift")
    from unittest.mock import patch
    with tempfile.TemporaryDirectory() as tmp, patch.object(block,"OUT",Path(tmp)):
        tensors = block.inventory()
    print("complete shards",len(list(block.ROOT.glob("model-*.safetensors"))),"of",len(block.LOCK["shards"]))
    config = source.Qwen4MoeTextConfig(**json.loads((block.ROOT/"config.json").read_text())["text_config"])
    config._experts_implementation = "batched_mm"
    with torch.device("meta"):
        module = source.Qwen4MoeTextDecoderLayer(config,0)
    weights = {}
    for name,t in tensors.items():
        weights[name] = torch.from_file(str(block.B/name),size=t["length"]//2,
                                        dtype=torch.bfloat16).view(t["shape"])
    module.load_state_dict({k:v.float() for k,v in weights.items()},strict=True,assign=True)
    return module.eval(),config,weights


def load():
    # E325–328 adapter retained only as the original control.
    module,config,weights = original_layer()
    model = Step(module).eval()
    a = module.linear_attn
    inputs = dict(hidden=torch.zeros(1,1,config.hc_count*config.hidden_size),
                  history=torch.zeros(1,a.conv_dim,a.conv_kernel_size-1),
                  memory=torch.zeros(1,a.num_v_heads,a.head_k_dim,a.head_v_dim))
    return model,inputs,weights


@torch.no_grad()
def audit():
    model,inputs,_ = load()
    ep = torch.export.export(model,(),kwargs=inputs,strict=False).run_decompositions({})
    nodes = [n for n in ep.graph.nodes if n.op=="call_function"]
    print("ops",collections.Counter(str(n.target) for n in nodes))
    print("state IO",[(name,tuple(v.shape)) for name,v in inputs.items()])
    print("outputs",[(s.kind.name,s.arg.name) for s in ep.graph_signature.output_specs])
    ops = collections.Counter(str(n.target) for n in nodes)
    check(len(ep.graph_signature.output_specs)==3 and all(s.kind.name=="USER_OUTPUT"
          for s in ep.graph_signature.output_specs),"functional outputs")
    check(ops["aten.topk.default"]==1 and ops["aten.index.Tensor"]==ops["aten.bmm.default"]==2,
          "dynamic expert selection")
    print("PASS upstream block exported with functional states and both dynamic matrix selections")


if __name__=="__main__":
    audit()
