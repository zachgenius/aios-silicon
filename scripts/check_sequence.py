"""Deterministic sparse/recurrent checkpoint and a separate dense NumPy oracle."""
import argparse
import json
from pathlib import Path
import numpy as np


DEFINITION = """
class Sequence:
    def __init__(self, config):
        self.tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.hold = aios_ops.DiagonalState(config.hidden_size)
        self.ffn = aios_ops.SparseSwiGLU(config.hidden_size, config.inner, config.experts, config.selected)
        self.output = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

    def forward(self, input_ids, **kwargs):
        h = self.hold(self.tokens(input_ids))
        return CausalLMOutputWithPast(logits=self.output(h + self.ffn(h)))
"""


def fixture(root, k=2):
    root.mkdir()
    cfg = dict(architectures=["Sequence"], layer_types=["recurrent"], num_hidden_layers=1,
               hidden_size=16, inner=24, experts=4, selected=k, vocab_size=64, max_position_embeddings=2048)
    (root/"config.json").write_text(json.dumps(cfg))
    (root/"tokenizer.json").write_text("{}")
    (root/"definition.py").write_text(DEFINITION)
    rng = np.random.default_rng(627)
    def matrix(*shape):
        return rng.normal(0,0.2,size=shape).astype("<f4")
    w = {"tokens.weight":matrix(64,16), "hold.decay":rng.uniform(.3,.9,16).astype("<f4"),
         "ffn.router.weight":matrix(4,16), "ffn.gate_up":matrix(4,48,16),
         "ffn.down":matrix(4,16,24), "output.weight":matrix(64,16)}
    # First two experts tie. Top-1 must prefer expert 0 when they win.
    w["ffn.router.weight"][1]=w["ffn.router.weight"][0]
    header, data = {}, bytearray()
    for name,a in w.items():
        start=len(data)
        data.extend(a.tobytes())
        header[name]=dict(dtype="F32", shape=a.shape, data_offsets=[start,len(data)])
    blob=json.dumps(header).encode()
    blob+=b" "*(-len(blob)%8)
    (root/"model.safetensors").write_bytes(len(blob).to_bytes(8,"little")+blob+data)
    return {name:a.astype(np.float64) for name,a in w.items()}


def reference(w,ids,k):
    state=np.zeros(16)
    rows=[]
    for token in ids:
        state=state*w["hold.decay"]+w["tokens.weight"][token]
        # Evaluate ALL experts, then mask and mix. The guest evaluates only k.
        logits=w["ffn.router.weight"]@state
        active=np.argsort(-logits,kind="stable")[:k]
        p=np.zeros_like(logits)
        p[active]=np.exp(logits[active]-logits.max())
        gate,up=np.split(w["ffn.gate_up"]@state,2,axis=1)
        expert=np.einsum("ehf,ef->eh",w["ffn.down"],gate*up/(1+np.exp(-gate)))
        rows.append(w["output.weight"]@(state+(p/p.sum())@expert))
    return np.stack(rows)


if __name__=="__main__":
    from check_source_capture import review
    import subprocess
    import sys
    cli=argparse.ArgumentParser()
    cli.add_argument("work",type=Path)
    cli.add_argument("--target",choices=("linux","m3-max"),required=True)
    args=cli.parse_args()
    work=args.work.resolve()
    work.mkdir(parents=True,exist_ok=False)
    tool=Path(__file__).resolve().parents[1]/"aios"
    for k in (1,2,4):
        src,pkg=work/f"src{k}",work/f"pkg{k}"
        weights=fixture(src,k)
        subprocess.run([sys.executable,tool,"compile",src,"--definition",src/"definition.py",
                        "--capacity","2048","--target",args.target,"-o",pkg],check=True)
        meta=json.loads((pkg/"guest.json").read_text())
        if meta.get("state_kind")!="diagonal" or meta["link_args"][2]!=256:
            raise ValueError("unexpected recurrent allocation")
        ids=[1,3,9,12,54,21,6,1,55,9,10,17]
        ref=work/f"ref{k}.npz"
        np.savez(ref, ids=ids, logits=reference(weights,ids,k), source=json.dumps(meta["source"]))
        review(pkg,[ref],None)
        expected=ids.copy()
        for _ in range(12):
            expected.append(int(reference(weights,expected,k)[-1].argmax()))
        cmd=[sys.executable,"-S",tool,"run",pkg,"--ids",",".join(map(str,ids)),"--tokens","12"]
        if json.loads(subprocess.check_output(cmd))!=expected[len(ids):]:
            raise ValueError("generated trajectory")
        print("PASS sparse generation",k,expected[len(ids):])
