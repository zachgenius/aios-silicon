"""A small independent source model exercises static capture without any ML packages."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from test_cli import call


# An intentionally unconventional decoder. No library class definitions, helper
# implementations or archive of previously captured nodes are needed for this test.
MODEL = """
import missing_module
raise RuntimeError("source must never execute")

class Example:
    def __init__(self, config):
        self.tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.proj = nn.Linear(2 * config.hidden_size, config.vocab_size, bias=False)
        self.reverse = config.reverse

    def forward(self, input_ids, attention_mask, cache, **kwargs):
        row = self.tokens(input_ids).view(1, 1, 1, -1)
        k, v = cache.update(row, row, 0)
        if self.reverse:
            x = v + k
        else:
            x = k + v
        masked = x + attention_mask.view(1, 1, 2, 1)
        return CausalLMOutputWithPast(logits=self.proj(masked.view(1, 1, -1)))
"""


class StaticCapture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = self.root = Path(tmp.name)
        self.cfg = dict(architectures=["Example"], num_hidden_layers=1, hidden_size=16,
                        max_position_embeddings=2, num_attention_heads=1, vocab_size=16, reverse=False)
        self.shard = root/"weights.safetensors"
        data = bytearray()
        header = {}
        for key, width in (("tokens.weight",16),("proj.weight",32)):
            start = len(data)
            data.extend(np.arange(width*16,dtype="<f2").tobytes())
            header[key] = dict(dtype="F16",shape=[16,width],data_offsets=[start,len(data)])
        blob = json.dumps(header).encode()
        blob += b" " * (-len(blob)%8)
        self.shard.write_bytes(len(blob).to_bytes(8,"little")+blob+data)
        (root/"tokenizer.json").write_text("{}")
        self.definition = root/"example.py"
        self.graph = root/"out.graph.json"
        self.args = [root,"--definition",self.definition,"--capacity",2]

    def capture(self, model=MODEL, reject=None):
        (self.root/"config.json").write_text(json.dumps(self.cfg))
        self.definition.write_text(model)
        call("capture", *self.args, "-o", self.graph, site=True, reject=reject)
        if reject:
            self.assertFalse(self.graph.exists())
        else:
            return json.loads(self.graph.read_text())["graph"]

    def test_checkpoint_position_limit(self):
        self.args[-1]=2049
        self.cfg["max_position_embeddings"]=2048
        self.capture(reject="decoder bounds")
        self.cfg["max_position_embeddings"]=16384
        self.args[-1]=8193
        self.capture(reject="guest capacity")

    def test_direct_compilation(self):
        g = self.capture()
        self.assertEqual([x[0] for x in g["calls"]],
                         ["embedding","index_copy","index_copy","add","add","linear"])
        direct, replay = self.root/"direct", self.root/"replay"
        call("compile", *self.args, "-o", direct, site=True)
        call("compile", self.root, "--graph", self.graph, "-o", replay, site=True)
        self.assertEqual((direct/"aios.json").read_bytes(),(replay/"aios.json").read_bytes())

    def test_semantic_branch(self):
        before = self.capture()
        self.graph.unlink()
        self.cfg["reverse"] = True
        after = self.capture()
        self.assertNotEqual(before["calls"],after["calls"])
        self.assertEqual(before["calls"][3][1],after["calls"][3][1][::-1])

    def test_declared_embedding_tie(self):
        self.cfg["tie_word_embeddings"] = True
        self.capture(reject="expected one static embedding tie")
        model = MODEL.replace("class Example:", """class Example:
    _tied_weights_keys = {"readout.weight": "tokens.weight"}""").replace(
            "self.reverse = config.reverse", """self.reverse = config.reverse
        self.readout = nn.Linear(config.hidden_size, config.vocab_size, bias=False)""").replace(
            "logits=self.proj(masked.view(1, 1, -1))", "logits=self.readout(self.proj(masked.view(1, 1, -1)))")
        self.capture(model.replace('"tokens.weight"', '"missing.weight"'), "tie does not name")
        self.capture(model.replace('"readout.weight"', '"other.weight"'), "missing tensor")
        self.capture(model.replace('"tokens.weight"', 'get_key()'), "invalid embedding tie")
        graph = self.capture(model)
        self.assertEqual(graph["calls"][0][1][0], graph["calls"][-1][1][1])

    def test_recurrent_guards(self):
        from check_sequence import fixture, DEFINITION
        for k in (0,5):
            src=self.root/f"bad{k}"
            fixture(src,k)
            call("capture",src,"--definition",src/"definition.py","-o",self.graph,
                 site=True,reject="sparse FFN geometry")
        (src/"definition.py").write_text(DEFINITION.replace("self.hold(self.tokens(input_ids))",
                                                            "self.tokens(input_ids)"))
        cfg=json.loads((src/"config.json").read_text())
        cfg["selected"]=2
        (src/"config.json").write_text(json.dumps(cfg))
        call("capture",src,"--definition",src/"definition.py","-o",self.graph,
             site=True,reject="output contract")

    def test_missing_binding(self):
        self.capture(MODEL.replace("self.tokens","self.renamed"), "missing tensor")

    def test_unknown_path(self):
        self.capture(MODEL.replace("x = k + v","x = k.unknown_method(v)"), "unsupported tensor method")

    def test_unknown_helper(self):
        self.capture(MODEL.replace("nn.Embedding","ExampleRMSNorm")+
                     "\nclass ExampleRMSNorm:\n    def forward(self,x): return x\n",
                     "unreviewed operator definition")

    def test_inline_tensor_helpers(self):
        original=self.capture()
        self.graph.unlink()
        factored=MODEL.replace("x = k + v","x = join_rows(k, right=v)") + """
def first(a,b,/):
    x = a + b
    return x

def join_rows(left, *, right, flip=False):
    return first(right,left) if flip else first(left,right)
"""
        self.assertEqual(self.capture(factored),original)
        self.graph.unlink()
        self.assertNotEqual(self.capture(factored.replace("flip=False","flip=True"))["calls"],original["calls"])

    def test_helper_guards(self):
        for expr,body,why in (
                ("pair(k,v)","def pair(a,b): return pair(a,b)","recursive"),
                ("pair(k,v)","def pair(a,b): return other(a,b)\ndef other(x,y): return pair(y,x)","recursive"),
                ("pair(k,v)","def pair(a,b): return next_row(a,x=b,x=b)\ndef next_row(a,x): return a+x","duplicate keyword"),
                ("pair(k,v)","def pair(a,b): return a + hidden","free variable"),
                ("pair(k,v)","def pair(a,b): return a if b else b","dynamic expression"),
                ("pair(k,v)","def pair(a,b): return a.detach()","unsupported nested"),
                ("pair(k,v)","def pair(a,b): return a + b if True else open('bad')","unsupported nested"),
                ("pair(k,v)","def pair(a,b): a.x=b; return a","local assignments"),
                ("pair(k,v)","def pair(a,b): return 1","return a tensor"),
                ("pair(k,v)","@decorate\ndef pair(a,b): return a+b","signature"),
                ("pair(k,v)","def pair(a,*,b): return a+b","helper arguments"),
                ("pair(k,v)","def pair(a,b=load()): return a+b","literal"),
                ("pair(k,v)","def pair(a,b): return a+b\npair=override","ambiguous"),
                ("pair(k,v)","def pair(a,b): return a+b\ndef pair(a,b): return b+a","ambiguous"),
                ("pair(k,b=v,b=v)","def pair(a,b): return a+b","duplicate keyword")):
            with self.subTest(body=body):
                self.capture(MODEL.replace("x = k + v","x = "+expr)+"\n"+body+"\n",why)

    def test_bad_geometry(self):
        self.cfg["hidden_size"] = 32
        self.capture(reject="invalid tensor binding")

    def test_no_dynamic_condition(self):
        self.capture(MODEL.replace("if self.reverse:", "if row:"),"data-dependent branch")

    def test_unsupported_positions(self):
        self.cfg["rope_scaling"] = dict(factor=2)
        self.capture(reject="standard rotary positions")

    def test_cache_binding_and_single_step_slice(self):
        control = self.capture()
        self.graph.unlink()
        row = "masked.view(1, 1, -1)"
        model = MODEL.replace("cache","past_key_values").replace(
            "past_key_values, **kwargs", "past_key_values, logits_to_keep=1, **kwargs")
        keep = "slice(-logits_to_keep,None) if isinstance(logits_to_keep,int) else logits_to_keep"
        self.assertEqual(control,self.capture(model.replace(row, row+"[:, "+keep+", :]")))
        self.graph.unlink()
        for selection in ("[:, :0, :]","[:, :, 1:]","[:, :, ::-1]"):
            self.capture(model.replace(row,row+selection),"nonidentity tensor slice")
        self.capture(model.replace("logits_to_keep=1","cache, logits_to_keep=1"),"ambiguous cache")

    def test_stored_window_size(self):
        self.cfg.update(sliding_window=2,use_sliding_window=0)
        self.capture(reject="invalid sliding window flag")
        self.cfg.update(use_sliding_window=False,layer_types=["sliding_attention"])
        self.capture(reject="uniform attention")
        del self.cfg["layer_types"]
        self.capture()

    def test_disabled_window(self):
        self.cfg.update(sliding_window=0,use_sliding_window=False)
        self.capture(reject="invalid sliding window")
        self.cfg["layer_types"]=["sliding_attention"]
        self.capture(reject="invalid sliding window")
        self.cfg["layer_types"]=["full_attention"]
        self.capture()

    def test_window_requires_attention(self):
        for bad in (False, 1, 2.0, -3, 3):
            self.cfg["sliding_window"] = bad
            self.capture(reject="invalid sliding window")
        self.cfg["sliding_window"] = 2
        self.capture(reject="sliding attention must cover every layer")
        self.cfg["layer_types"] = ["full_attention"]
        self.capture(reject="uniform attention")

    def test_nested_rotary(self):
        self.cfg["rope_parameters"] = dict(rope_type="linear",rope_theta=10000.)
        self.capture(reject="default rotary")
        self.cfg["rope_parameters"]["rope_type"] = "default"
        self.cfg["rope_theta"] = 5000.
        self.capture(reject="conflicting rotary")
        self.cfg["rope_theta"] = 10000.
        self.capture()

    def test_static_fallback(self):
        self.capture(MODEL.replace("if self.reverse:", "if row or self.reverse:"), "dynamic fallback")
        self.capture(MODEL.replace(
            "config.hidden_size", "(getattr(config, 'width', None) or config.hidden_size)"))

    def test_conflicting_frontends(self):
        call("compile", *self.args, "--graph", self.graph, "-o", self.root/"out", site=True,
             reject="not allowed with argument")


if __name__ == "__main__":
    unittest.main()
