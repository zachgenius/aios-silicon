"""Symbolic decoder operations. Tensor data stays in the original shards."""
import json
import numpy as np

from decoder_graph import LIMIT, tensor, expert_keys
from ir import Graph, check
from optimize import fuse
from state import transition
from memory import lifetimes
from typed_ops import operation


def config_for(source, capacity):
    cfg = json.loads((source/"config.json").read_text())
    rope = cfg.get("rope_parameters")
    if rope is not None:
        check(isinstance(rope,dict) and set(rope)=={"rope_type","rope_theta"}
              and rope["rope_type"]=="default" and type(rope["rope_theta"]) in (float,int)
              and 1 < rope["rope_theta"] <= 1e10, "only default rotary parameters supported")
        for key in ("rope_theta","rotary_emb_base"):
            check(cfg.get(key,rope["rope_theta"])==rope["rope_theta"], "conflicting rotary base")
        cfg["rope_theta"] = rope["rope_theta"]
    n = cfg["num_hidden_layers"]
    check(type(n) is int and 1<=n<=256,"layer count")
    if {"state_size","time_step_rank","conv_kernel"}<=cfg.keys():
        from selective import configure
        configure(cfg)
    check(type(cfg["max_position_embeddings"]) is int
          and 2 <= capacity <= min(8192, cfg["max_position_embeddings"]),
          "decoder bounds")
    if cfg.get("layer_types")==["recurrent"]*n:
        check(cfg.get("sliding_window") is None and not cfg.get("quantization_config"),
              "recurrent configuration")
        cfg["sliding_window"] = None
        return cfg
    check(type(cfg.get("use_sliding_window", False)) is bool, "invalid sliding window flag")
    window = cfg.get("sliding_window")
    if (type(window) is int and window==0 and cfg.get("use_sliding_window") is False
            and cfg.get("layer_types")==["full_attention"]*n):
        # A disabled window can be serialized as zero on an explicit full schedule.
        cfg["sliding_window"]=window=None
    check(window is None or (type(window) is int and 2 <= window <= cfg["max_position_embeddings"]),
          "invalid sliding window")
    # Some checkpoints serialize the configured size even with the
    # independent enable flag off. An explicit layer list must agree.
    if cfg.get("use_sliding_window") is False:
        cfg["sliding_window"]=window=None
    layers = ["full_attention" if window is None else "sliding_attention"]*n
    if window is not None and "max_window_layers" in cfg and "layer_types" not in cfg:
        start=cfg["max_window_layers"]
        check(type(start) is int and 0<=start<n,"ambiguous window boundary")
        layers[:start]=["full_attention"]*start
    layers = cfg.get("layer_types", layers)
    check(isinstance(layers,list) and len(layers)==n
          and all(kind in ("full_attention","sliding_attention") for kind in layers)
          and ("sliding_attention" in layers)==(window is not None)
          and (not cfg.get("use_sliding_window") or window is not None),
          "expected uniform attention or explicit mixed layer schedule")
    check(not any(cfg.get(k) for k in ("rope_scaling",
              "rope_interleaved", "quantization_config")),
          "only standard rotary positions supported")
    heads = cfg["num_attention_heads"]
    check(0 < heads <= 2048, "head count")
    if cfg.get("head_dim") is None:
        check(cfg["hidden_size"] % heads == 0, "non-integral attention head width")
        cfg["head_dim"] = cfg["hidden_size"] // heads
    cfg.setdefault("num_key_value_heads", heads)
    check(0 < cfg["num_key_value_heads"] <= heads and heads % cfg["num_key_value_heads"] == 0,
          "key/value groups")
    for k, v in dict(pad_token_id=None, router_jitter_noise=0., layer_types=layers, sliding_window=None,
                     attention_dropout=0., hidden_dropout=0., mlp_bias=False, attention_bias=None,
                     rope_parameters={"partial_rotary_factor":cfg.get("rotary_pct", 1.)}).items():
        cfg.setdefault(k, v)
    return cfg


def cache_rows(cfg, capacity):
    return [min(capacity,cfg["sliding_window"]) if kind=="sliding_attention" else capacity
            for kind in cfg["layer_types"]]


class Decoder:
    def __init__(self, source, origin, capacity):
        self.cfg = config_for(source, capacity)
        self.source, self.origin = source, origin
        self.headers, self.keys, self.weights = {}, {}, {}
        for name in origin:
            if not name.endswith(".safetensors"):
                continue
            with (source/name).open("rb") as f:
                size = int.from_bytes(f.read(8), "little")
                check(0 < size <= LIMIT, "tensor header size")
                table = json.loads(f.read(size))
                self.headers[name] = (8+size, table)
            for key in table.keys() - {"__metadata__"}:
                check(key not in self.keys, "duplicate tensor "+key)
                self.keys[key] = name
        self.g = Graph()
        self.ids = self.g.input("input_ids", (1,1), "int64")
        self.pos = self.g.input("position", (1,), "int64")
        self.recurrent = self.cfg["layer_types"][0]=="recurrent"
        self.selective = self.recurrent and "time_step_rank" in self.cfg
        self.window = self.cfg["sliding_window"]
        self.attention_mask = object() if self.window else None
        self.attended = 0
        self.rows = cache_rows(self.cfg, capacity)
        capacity = max(self.rows)
        self.mask = self.g.input("mask", (1,1,1,capacity), "float32")
        self.capacity, self.state = capacity, []
        self.short_mask = self.mask
        if min(self.rows)<capacity:
            self.short_mask = self.g.emit("mask_prefix",[self.mask],(1,1,1,min(self.rows)),None)
        self.embedding = self.tie = None
        self.tied = False
        self.ignored = set()
        self.expert_layouts = {}

    def weight(self, key, shape):
        if key in self.weights:
            check(self.weights[key].shape == shape, "inconsistent tied weight")
            return self.weights[key]
        check(key in self.keys, "missing tensor "+key)
        ref = (self.keys[key], key)
        v = self.g.value(shape, "float32")
        # Validate the original header and byte extent before accepting a reference.
        tensor(self.source, self.origin, self.headers, ref, v)
        self.g.constants[v.slot] = ref
        self.weights[key] = v
        return v

    def expert_path(self,key):
        # One historical module rename. Do not search by shape or cross layers.
        legacy=key.replace(".mlp.",".block_sparse_moe.")
        if key in self.keys:
            return key
        # Older grouped checkpoints stored the router one level deeper.
        if key.endswith(".router.weight"):
            nested=key.removesuffix(".weight")+".layer.weight"
            if nested in self.keys:
                return nested
        return legacy if legacy in self.keys else key

    def expert_weight(self,key,shape,role):
        prefix=key.rsplit(".",1)[0]
        direct=self.expert_path(key)
        # A whole bank must use one unambiguous module path and layout.
        choices=[(p,marker) for p in {prefix,prefix.replace(".mlp.",".block_sparse_moe.")}
                 for marker in ("expert_stack","expert_projections")
                 if expert_keys(p,role,1,marker)[0] in self.keys]
        if prefix.endswith(".experts"):
            old=prefix.removesuffix(".experts")+(".input_linear.weight" if role=="gate_up"
                                                     else ".output_linear.weight")
            if old in self.keys:
                choices.append((prefix,"grouped"))
        if direct in self.keys:
            choices.append((direct.rsplit(".",1)[0],"stacked"))
        check(len(choices)==1 and self.expert_layouts.setdefault(prefix,choices[0])==choices[0],
              "missing, mixed or ambiguous expert layout")
        prefix,marker=choices[0]
        if marker=="grouped":
            return self.weight(old,shape)
        if marker=="stacked":
            return self.weight(direct,shape)
        keys=expert_keys(prefix,role,shape[0],marker)
        check(all(k in self.keys and k not in self.ignored for k in keys),"missing or repeated expert matrix")
        ref=(marker,prefix,role,tuple(self.keys[k] for k in keys))
        v=self.g.value(shape,"float32")
        self.g.constants[v.slot]=ref
        self.ignored.update(keys)
        return v

    def layer(self, kind, path, args, kw, x):
        g = self.g
        key = path+".weight"
        bias = path+".bias"
        if kind=="SelectiveScan":
            from selective import lower
            return lower(self,path,x)
        if kind in ("SparseSwiGLU","DiagonalState"):
            from sparse_ops import layer
            return layer(self,kind,path,args,x)
        if kind == "Dropout":
            return x
        if kind == "Embedding":
            check(x == self.ids and self.embedding is None, "token embedding")
            self.embedding = key
            return g.gather(self.weight(key, args[:2]), x)
        if kind == "Linear":
            k, n = args
            if self.tie and key == self.tie[0]:
                check(self.embedding == self.tie[1], "tie does not name token embedding")
                if key in self.keys:
                    a = self.weight(self.embedding, (n,k))
                    ref = (self.keys[key], key)
                    left, right = [tensor(self.source,self.origin,self.headers,r,a)
                                   for r in (g.constants[a.slot],ref)]
                    check(left.fmt == right.fmt and np.array_equal(left.raw, right.raw),
                          "tied weights differ")
                    self.ignored.add(key)
                key = self.embedding
                self.tied = True
            elif not self.tie and key == "lm_head.weight" and key not in self.keys and "embed_out.weight" in self.keys:
                # Legacy untied checkpoint rename, independent of embedding sharing.
                key = "embed_out.weight"
            w = self.weight(key, (n,k))
            use_bias = kw.get("bias", True)
            if use_bias is None:
                use_bias = bias in self.keys
            b = self.weight(bias, (n,)) if use_bias else None
            return g.matmul(x, w, b, linear=True)
        n, = args
        eps = kw["eps"]
        check(type(eps) is float and 0 < eps < 1 and n == x.shape[-1], "norm geometry")
        if kind == "RMSNorm":
            return g.emit("rms_scale", [x, self.scalar(eps), self.weight(key,(n,))], x.shape, None)
        check(kind == "LayerNorm", "unsupported layer "+kind)
        return g.emit("layer_norm", [x,self.weight(key,(n,)),self.weight(bias,(n,))],
                      x.shape, None, epsilon=eps)

    def scalar(self, x):
        return self.g.constant(np.asarray(x, dtype="<f4"))

    def cat(self, a, b):
        return self.g.emit("cat", [a,b], (*a.shape[:-1],a.shape[-1]+b.shape[-1]),
                           None, axis=len(a.shape)-1)

    def split(self, x, width):
        return tuple(self.g.emit("slice", [x], (*x.shape[:-1],n), None,
                                 axis=len(x.shape)-1, start=start, step=1)
                     for start,n in ((0,width),(width,x.shape[-1]-width)))

    def rotary(self, position):
        check(position == self.pos.view((1,1)), "position IDs")
        g = self.g
        d = self.cfg["head_dim"]
        width = int(d*self.cfg.get("rotary_pct", 1.))
        base = self.cfg.get("rope_theta", self.cfg.get("rotary_emb_base"))
        check(2 <= width <= d <= 4096 and width%2 == 0 and 1 < base <= 1e10, "rotary geometry")
        inv = 1/np.power(np.float32(base), np.arange(0,width,2,dtype="<f4")/width)
        cursor = g.emit("_to_copy", [self.pos.view((1,1,1))], (1,1,1), None)
        phase = g.point("mul", cursor, g.constant(inv))
        angles = self.cat(phase,phase)
        return tuple(g.point("mul", g.point(op,angles), self.scalar(1.)) for op in ("cos","sin"))

    def rotate(self, q, k, cos, sin):
        g = self.g
        width = cos.shape[-1]
        def apply(x):
            a = g.point("mul", x, cos.view((1,1,1,width)))
            first, last = self.split(x,width//2)
            rot = self.cat(g.point("neg",last),first)
            return g.point("add", a, g.point("mul",rot,sin.view((1,1,1,width))))
        if width == q.shape[-1]:
            return apply(q), apply(k)
        q, tail_q = self.split(q,width)
        k, tail_k = self.split(k,width)
        a, b = apply(q), apply(k)
        return self.cat(a,tail_q), self.cat(b,tail_k)

    def update(self, k, v, index):
        check(not self.recurrent and index*2 == len(self.state) and k.shape == v.shape, "cache order")
        for x in (k,v):
            shape = (*x.shape[:2], self.rows[index], x.shape[-1])
            old = self.g.input("state_"+str(len(self.state)),shape,"float32")
            self.state.append(self.g.emit("index_copy",[old,self.pos,x],shape,None))
        return tuple(self.state[-2:])

    def attention(self, q, k, v, mask, *, scaling, dropout, sliding_window=None):
        local = self.cfg["layer_types"][self.attended]=="sliding_attention"
        rows = self.rows[self.attended]
        if self.cfg.get("attention_multiplier") is not None:
            check(type(scaling) in (float,int) and 0<scaling<=1e6
                  and scaling==self.cfg["attention_multiplier"],"attention multiplier")
        check(dropout == 0 and sliding_window == (self.window if local else None), "attention contract")
        check(mask is (self.attention_mask if local else self.mask), "attention mask")
        if self.window:
            check(len(self.state)==2*(self.attended+1) and (k,v)==tuple(self.state[-2:]),
                  "expected matching KV pair")
        self.attended += 1
        mask = self.short_mask if local else self.mask
        g = self.g
        heads, banks, width = q.shape[1], k.shape[1], k.shape[-1]
        check(heads == self.cfg["num_attention_heads"] and banks == self.cfg["num_key_value_heads"]
              and q.shape == (1,heads,1,width) and k.shape == v.shape == (1,banks,rows,width),
              "attention geometry")
        if banks != heads:
            def replicate(x):
                t = x.view((1,banks,1,rows,width))
                return g.expand(t,(1,banks,heads//banks,rows,width)).view((1,heads,rows,width))
            k,v = replicate(k),replicate(v)
        scores = g.matmul(q,g.permute(k,(0,1,3,2)))
        weights = g.reduce("softmax",g.point("add",g.point("mul",scores,self.scalar(scaling)),mask),-1)
        return g.matmul(weights,v).view((1,1,heads,width)), weights

    def finish(self, logits):
        check(logits.shape == (1,1,self.cfg["vocab_size"]) and len(self.state)==(1 if self.recurrent and not self.selective else 2)*self.cfg["num_hidden_layers"],
              "output contract")
        check(not self.tie or self.tied, "unused embedding tie")
        check(not self.window or self.attended == self.cfg["num_hidden_layers"],
              "sliding attention must cover every layer")
        unused = self.keys.keys() - self.weights.keys() - self.ignored
        # Older checkpoints can store fixed causal masks and position buffers.
        unexpected = sorted(k for k in unused if not k.endswith((".attention.bias", ".attention.masked_bias",
                                                              ".rotary_emb.inv_freq")))
        check(not unexpected, f"unused tensors {unexpected[:3]}")
        self.g.outputs = {str(i):x for i,x in enumerate([logits,*self.state])}
        g = fuse(self.g)
        transition(g,self.capacity,window=True,layer_rows=self.rows)
        lifetimes(g)
        refs = {i:x for i,x in g.constants.items() if isinstance(x,tuple)}
        formats = {i:tensor(self.source,self.origin,self.headers,ref,g.values[i]).fmt for i,ref in refs.items()}
        if self.selective:
            check(all(fmt=="float32" for fmt in formats.values()),"selective weights require FP32")
        for op,args,y,_ in g.calls:
            operation(op,args,y,g.attrs.get(y.slot,{}),tuple(formats.get(x.slot,x.dtype) for x in args))
        print("static capture",len(refs),"tensor references",len(unused),"legacy buffers")
        return g,refs
