"""Read a restricted inference path from a trusted Python definition as syntax.

No model module is imported. Calls dispatch only to symbolic operators below.
Class definitions provide composition, tensor paths, control flow and ordering.
"""
import ast
from dataclasses import dataclass
from math import prod

from ir import Value, check
from source_ops import Decoder
from source_helpers import Helpers
from operator_contracts import intrinsic
from sparse_capture import Parameter, classify, lower


CAUSAL_MASK = object()
SLIDING_MASK = object()
MASKS = {"create_causal_mask": CAUSAL_MASK, "create_sliding_window_causal_mask": SLIDING_MASK}


@dataclass
class Module:
    name: str
    path: str
    fields: dict


@dataclass
class Layer:
    kind: str
    path: str
    args: tuple
    kw: dict


def assign(target, value, scope):
    if isinstance(target,ast.Name):
        scope[target.id] = value
    elif isinstance(target,ast.Tuple):
        for item,part in zip(target.elts,value,strict=True):
            assign(item,part,scope)
    elif (isinstance(target,ast.Subscript) and isinstance(target.value,ast.Name)
          and isinstance(target.slice,ast.Constant) and target.slice.value=="sliding_attention"):
        mapping=scope[target.value.id]
        check(isinstance(mapping,dict) and set(mapping)=={"full_attention"}, "mask mapping")
        mapping[target.slice.value]=value
    elif isinstance(target,ast.Attribute) and ast.unparse(target.value) == "self":
        scope["self"].fields[target.attr] = value
    else:
        raise ValueError("unsupported assignment")


class Reader:
    def __init__(self, data, decoder):
        self.d = decoder
        self.classes, self.functions, self.ties = {}, {}, {}
        tree=ast.parse(data)
        self.helpers=Helpers(tree)
        for node in tree.body:
            if isinstance(node,ast.ClassDef):
                self.classes[node.name] = {x.name:x for x in node.body if isinstance(x,ast.FunctionDef)}
                self.ties[node.name] = [x.value for x in node.body if isinstance(x,ast.Assign)
                    and any(isinstance(t,ast.Name) and t.id=="_tied_weights_keys" for t in x.targets)]
            if isinstance(node,ast.FunctionDef):
                self.functions[node.name] = node
        self.mixers=set()
        if decoder.selective:
            from selective import mixer
            self.mixers={k for k,v in self.classes.items() if mixer(v,self.functions)}
            check(len(self.mixers)==1,"missing selective mixer")
        self.budget = 500000
        self.operators = {}
        self.method_locals = {}
        self.locals = set()
        self.sparse = {name:classify(methods.get("forward")) for name,methods in self.classes.items()}

    def operator(self, name, fn):
        # Each decoder layer shares the same parsed helper definitions.
        if (name,fn) not in self.operators:
            self.operators[name,fn] = intrinsic(name,fn,resolve_repeat=self.replication)
        return self.operators[name,fn]

    def replication(self, name):
        check(name in self.helpers.available, "missing or ambiguous replication helper")
        return self.operator("repeat_kv",self.functions[name])

    def read(self):
        d = self.d
        name, = d.cfg["architectures"]
        if d.cfg.get("tie_word_embeddings") is True:
            declarations = self.ties[name]
            check(len(declarations)==1 and isinstance(declarations[0],ast.Dict)
                  and len(declarations[0].keys)==1, "expected one static embedding tie")
            declaration = declarations[0]
            pair = (declaration.keys[0], declaration.values[0])
            check(all(isinstance(v,ast.Constant) and isinstance(v.value,str)
                      and v.value.endswith(".weight") for v in pair), "invalid embedding tie")
            d.tie = tuple(v.value for v in pair)
            check(d.tie[0]!=d.tie[1], "self-referential embedding tie")
        root = self.construct(name, "", (d.cfg,), {})
        fields={a.arg for a in self.classes[name]["forward"].args.args}
        slots=fields & {"cache","past_key_values"}
        check(len(slots)<=1,"ambiguous cache binding")
        self.cache_name=next(iter(slots),"cache")
        inputs=dict(input_ids=d.ids,position_ids=d.pos.view((1,1)),attention_mask=d.mask,
                    use_cache=True,inputs_embeds=None,labels=None,logits_to_keep=1)
        inputs[self.cache_name]=d
        out=self.method(root,"forward",(),inputs)
        return d.finish(out["logits"])

    def construct(self, name, path, args, kw):
        if name in self.mixers:
            check(len(args)==1 and args[0] is self.d.cfg and set(kw)=={"layer_idx","initialize_mixer_weights"}
                  and kw["initialize_mixer_weights"] is False,"selective mixer arguments")
            return Layer("SelectiveScan",path,args,kw)
        if name in ("aios_ops.SparseSwiGLU","aios_ops.DiagonalState"):
            check(not kw,"sequence operator keywords")
            return Layer(name.split(".")[1],path,args,kw)
        if name.startswith("nn."):
            allowed = {"nn.Embedding":set(), "nn.Linear":{"bias"}, "nn.LayerNorm":{"eps"}, "nn.Dropout":set()}
            check(name in allowed and kw.keys() <= allowed[name], "unknown module or arguments "+name)
            return Layer(name[3:],path,args,kw)
        for op in ("RMSNorm","RotaryEmbedding"):
            if name.endswith(op):
                self.operator(op,self.classes[name]["forward"])
                if op == "RMSNorm":
                    check(kw.keys() == {"eps"}, "RMS arguments")
                return Layer(op,path,args,kw)
        obj = Module(name,path,dict(config=self.d.cfg, training=False))
        self.method(obj,"__init__",args,kw)
        return obj

    def method(self, obj, name, args, kw):
        fn = self.classes[obj.name][name]
        params = [x.arg for x in fn.args.args[1:]]
        check(len(args)<=len(params) and not set(params[:len(args)]) & kw.keys(), "argument binding")
        env = dict(zip(params,args))
        extras = {}
        for k,v in kw.items():
            if k in params:
                env[k] = v
            else:
                extras[k] = v
        check(not extras or fn.args.kwarg, "unknown keyword")
        if fn.args.kwarg:
            env[fn.args.kwarg.arg] = extras
        for key,node in zip(reversed(params),reversed(fn.args.defaults)):
            if key not in env:
                env[key] = self.expr(node,env)
        check(set(params)<=env.keys(), "missing function input")
        env["self"] = obj
        if fn not in self.method_locals:
            self.method_locals[fn] = {n.id for n in ast.walk(fn)
                                      if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store)}
        previous,self.locals = self.locals,self.method_locals[fn]
        try:
            result = self.block(fn.body,env)
        finally:
            self.locals = previous
        check(name=="__init__" or result is not None, "missing return")
        return result

    def block(self, body, env):
        for stmt in body:
            if isinstance(stmt,(ast.Assign,ast.AnnAssign)):
                if isinstance(stmt,ast.Assign):
                    target, = stmt.targets
                else:
                    target = stmt.target
                path = ""
                if isinstance(target,ast.Attribute):
                    path = ".".join(filter(None,(env["self"].path,target.attr)))
                assign(target,self.expr(stmt.value,env,path),env)
            elif isinstance(stmt,ast.If):
                test = self.expr(stmt.test,env)
                check(type(test) is bool, "data-dependent branch")
                out = self.block(stmt.body if test else stmt.orelse,env)
                if out is not None:
                    return out
            elif isinstance(stmt,ast.For):
                check(not stmt.orelse, "loop else")
                for v in self.expr(stmt.iter,env):
                    assign(stmt.target,v,env)
                    out = self.block(stmt.body,env)
                    if out is not None:
                        return out
            elif isinstance(stmt,ast.Return):
                return self.expr(stmt.value,env)
            elif isinstance(stmt,ast.Expr) and (isinstance(stmt.value,ast.Constant) or
                    ast.unparse(stmt.value) in ("super().__init__()", "super().__init__(config)", "self.post_init()")
                    or (self.d.selective and ast.unparse(stmt.value)=="self._register_load_state_dict_pre_hook(self.load_hook)")):
                continue
            else:
                raise ValueError(f"unsupported statement at line {stmt.lineno}")

    def expr(self, node, env, path=""):
        self.budget -= 1
        check(self.budget>0, "source work limit")
        def get(x):
            return self.expr(x,env)
        if isinstance(node,ast.Name):
            if self.d.selective and node.id=="torch" and node.id not in env:
                return {"float32":"float32"}
            if node.id in MASKS and node.id not in env:
                return MASKS[node.id]
            return env[node.id]
        if isinstance(node,ast.Constant):
            return node.value
        if isinstance(node,ast.Attribute):
            a = get(node.value)
            if self.d.selective and isinstance(a,Layer) and node.attr=="weight" and a.kind in ("Linear","RMSNorm"):
                return {"dtype":"float32"}
            if isinstance(a,Value) and node.attr=="shape":
                return a.shape
            if isinstance(a,Module):
                a = a.fields
            check(isinstance(a,dict), "unknown field "+node.attr)
            return a[node.attr]
        if isinstance(node,ast.NamedExpr):
            v = get(node.value)
            assign(node.target,v,env)
            return v
        if isinstance(node,ast.IfExp):
            test = get(node.test)
            check(type(test) is bool, "dynamic expression")
            return get(node.body if test else node.orelse)
        if isinstance(node,ast.Tuple):
            return self.arguments(node.elts,env)
        if isinstance(node,ast.Slice):
            return slice(*(get(i) if i else None for i in (node.lower,node.upper,node.step)))
        if isinstance(node,ast.Subscript):
            key = get(node.slice)
            if ast.unparse(node.value)=="ACT2FN":
                check(key in ("gelu","silu"), "activation")
                return Layer(key,path,(),{})
            value=get(node.value)
            if isinstance(value,Value):
                # Capture has exactly one time step. A slice can disappear
                # only when it selects each element once in original order.
                check(isinstance(key,tuple) and len(key)==len(value.shape) and
                      all(isinstance(k,slice) and range(n)[k]==range(n)
                          for k,n in zip(key,value.shape,strict=True)), "nonidentity tensor slice")
                return value
            return value[key]
        if isinstance(node,ast.Dict):
            return {get(k):get(v) for k,v in zip(node.keys,node.values,strict=True)}
        if isinstance(node,ast.UnaryOp):
            if isinstance(node.op,ast.USub):
                return -get(node.operand)
            if isinstance(node.op,ast.Not):
                test = get(node.operand)
                check(type(test) is bool, "dynamic test")
                return not test
        if isinstance(node,ast.Compare):
            op, = node.ops
            a,b = get(node.left),get(node.comparators[0])
            if isinstance(op,ast.Is): return a is b
            if isinstance(op,ast.IsNot): return a is not b
            if isinstance(op,ast.In): return a in b
            if isinstance(op,ast.NotIn):
                check(type(a) is int and isinstance(b,list) and all(type(i) is int for i in b),
                      "static layer list")
                return a not in b
            if isinstance(op,ast.Gt) and type(a) is type(b) is int: return a>b
            if isinstance(op,ast.Eq) and not isinstance(a,Value) and not isinstance(b,Value): return a == b
        if isinstance(node,ast.BoolOp) and isinstance(node.op,ast.And):
            for x in node.values:
                flag = get(x)
                check(type(flag) is bool, "dynamic condition")
                if not flag:
                    return False
            return True
        if isinstance(node,ast.BoolOp) and isinstance(node.op,ast.Or):
            for item in node.values:
                value = get(item)
                check(value is None or type(value) in (bool,int), "dynamic fallback")
                if value:
                    break
            return value
        if isinstance(node,ast.BinOp):
            a,b = get(node.left),get(node.right)
            if isinstance(a,Value) and isinstance(b,Value):
                return self.d.g.point({ast.Add:"add",ast.Mult:"mul"}[type(node.op)],a,b)
            if isinstance(a,Value) and type(b) in (float,int) and isinstance(node.op,(ast.Mult,ast.Div)):
                check(1e-12<=abs(b)<=1e12,"invalid scalar scale")
                return self.d.g.point("mul" if isinstance(node.op,ast.Mult) else "div",a,self.d.scalar(b))
            if type(a) is type(b) is int:
                if isinstance(node.op,ast.Add): return a+b
                if isinstance(node.op,ast.Mod) and b>0: return a%b
            if isinstance(node.op,ast.BitXor): return a ^ b
            if isinstance(node.op,ast.FloorDiv): return a // b
            if isinstance(node.op,ast.Mult): return a*b
            if isinstance(node.op,ast.Pow) and b == -0.5: return a**b
        if isinstance(node,ast.Call):
            return self.call(node,env,path)
        raise ValueError(f"unsupported {type(node).__name__} at line {node.lineno}")

    def arguments(self, nodes, env):
        result = []
        for node in nodes:
            if isinstance(node,ast.Starred):
                result.extend(self.expr(node.value,env))
            else:
                result.append(self.expr(node,env))
        return tuple(result)

    def call(self, node, env, path):
        d = self.d
        fn = ast.unparse(node.func)
        if self.helpers.stack:
            # prepare() restricts nested calls to local functions and plain
            # keywords. Never substitute a similarly named library intrinsic.
            check(isinstance(node.func,ast.Name) and fn in self.helpers.available
                  and fn not in env,"invalid nested helper binding")
            args=self.arguments(node.args,env)
            kw={item.arg:self.expr(item.value,env) for item in node.keywords}
            check(len(kw)==len(node.keywords),"duplicate keyword")
            return self.helpers.inline(fn,args,kw,self)
        if fn=="nn.Parameter" and self.sparse.get(env["self"].name):
            init, = node.args
            check(isinstance(init,ast.Call) and ast.unparse(init.func) in ("torch.empty","torch.zeros") and
                  not init.keywords and not node.keywords and path,"static parameter initializer")
            shape=self.arguments(init.args,env)
            check(all(type(n) is int and n>0 for n in shape),"parameter extent")
            return Parameter(path,shape)
        if fn=="nn.ModuleList":
            comp, = node.args
            gen, = comp.generators
            check(not gen.ifs and not gen.is_async, "module loop")
            result = []
            for i,v in enumerate(self.expr(gen.iter,env)):
                scope = env.copy()
                assign(gen.target,v,scope)
                result.append(self.expr(comp.elt,scope,f"{path}.{i}"))
            return result
        if fn=="ALL_ATTENTION_FUNCTIONS.get_interface":
            check(len(node.args)==2 and not node.keywords and isinstance(node.args[1],ast.Name)
                  and "ALL_ATTENTION_FUNCTIONS" not in env and "ALL_ATTENTION_FUNCTIONS" not in self.locals,
                  "attention backend")
            implementation = node.args[1].id
            check(implementation not in env and implementation not in self.locals
                  and implementation in self.helpers.available, "missing or ambiguous attention helper")
            variant = self.operator("eager_attention_forward",self.functions[implementation])
            if variant == "plain":
                check(d.cfg["num_attention_heads"]==d.cfg["num_key_value_heads"], "attention heads")
            return Layer("attention",path,(variant,),{})
        if fn=="isinstance":
            check(len(node.args)==2 and not node.keywords and isinstance(node.args[1],ast.Name)
                  and node.args[1].id in ("dict","int") and node.args[1].id not in env
                  and "isinstance" not in env,"type test")
            x=self.expr(node.args[0],env)
            return isinstance(x,dict if node.args[1].id=="dict" else int)
        args = self.arguments(node.args,env)
        kw = {}
        for item in node.keywords:
            x = self.expr(item.value,env)
            if item.arg is None:
                check(isinstance(x,dict) and not kw.keys() & x.keys(), "keyword expansion")
                kw.update(x)
            else:
                check(item.arg not in kw,"duplicate keyword")
                kw[item.arg] = x
        if fn=="F.sigmoid":
            x,=args
            check(not kw and "F" not in env and isinstance(x,Value),"sigmoid input")
            return d.g.point("sigmoid",x)
        if fn=="torch.nn.Linear" and "torch" not in env:
            fn="nn.Linear"
        if d.selective and fn=="MambaOutput":
            check(not args and set(kw)=={"last_hidden_state","cache","hidden_states"}
                  and kw["cache"] is d and kw["hidden_states"] is None,"selective output")
            return {0:kw["last_hidden_state"],**kw}
        if d.selective and fn=="MambaCausalLMOutput":
            check(not args and set(kw)=={"loss","logits","cache","hidden_states"}
                  and kw["cache"] is d and kw["loss"] is kw["hidden_states"] is None,"selective logits")
            return kw
        if fn.startswith(("nn.","aios_ops.")) or fn in self.classes:
            return self.construct(fn,path,args,kw)
        if fn=="slice" and fn not in env:
            check(not kw and len(args) in (2,3) and all(x is None or type(x) is int for x in args),
                  "slice arguments")
            return slice(*args)
        if fn=="range":
            check(len(args)==1 and 0<=args[0]<=256, "layer count")
            return range(*args)
        if fn=="enumerate": return enumerate(*args)
        if fn=="hasattr": return args[1] in args[0]
        if fn=="getattr": return args[0].get(*args[1:])
        if fn=="int": return int(*args)
        factory = env.get(fn, MASKS.get(fn))
        if isinstance(node.func,ast.Name) and (factory is CAUSAL_MASK or factory is SLIDING_MASK):
            check(not args and set(kw)=={"config","inputs_embeds","attention_mask",self.cache_name,"position_ids"}
                  and kw["attention_mask"]==d.mask and kw[self.cache_name] is d and kw["config"] is d.cfg
                  and kw["position_ids"]==d.pos.view((1,1)), "causal mask")
            # Some definitions build both masks even for all-full schedules.
            # An inactive mask must never satisfy the full attention contract.
            if factory is SLIDING_MASK and d.window is None:
                return SLIDING_MASK
            return d.attention_mask if factory is SLIDING_MASK else d.mask
        if fn=="apply_rotary_pos_emb":
            self.operator("rotate_half",self.functions["rotate_half"])
            variant = self.operator(fn,self.functions[fn])
            if variant == "full":
                check(d.cfg.get("rotary_pct",1.)==1., "full rotary expected")
            check(not kw, "rotary arguments")
            return d.rotate(*args)
        if fn=="MoeModelOutputWithPast":
            check(not args and set(kw)=={"last_hidden_state","cache"},"inference outputs")
            return dict(hidden_states=None,attentions=None,router_logits=None,**kw)
        if fn=="MoeCausalLMOutputWithPast":
            check(not args and kw.get("aux_loss") is None and kw.get("router_logits") is None,
                  "only terminal logits supported")
            return kw
        if fn=="BaseModelOutputWithPast":
            return dict(hidden_states=None,attentions=None,**kw)
        if fn=="CausalLMOutputWithPast": return kw
        if fn=="slice_logits_to_keep":
            check(args[1]==1 and args[0].shape[1]==1,"logit slice")
            return args[0]
        if isinstance(node.func,ast.Name) and fn in self.functions and fn not in env:
            return self.helpers.inline(fn,args,kw,self)
        if isinstance(node.func,ast.Attribute):
            obj = self.expr(node.func.value,env)
            method = node.func.attr
            if obj is d and method=="update":
                check(set(kw)<= {"kwargs"}, "cache arguments")
                self.inference_flags(kw.get("kwargs",{}))
                return d.update(*args)
            if isinstance(obj,Value):
                return self.tensor_method(obj,method,args,kw)
            if isinstance(obj,dict) and method=="get":
                return obj.get(*args)
            check(isinstance(obj,Module), "unsupported method "+method)
            target = obj.fields[method]
        else:
            target = self.expr(node.func,env)
        if isinstance(target,Module):
            kind = self.sparse.get(target.name)
            if kind:
                check(not kw,"sparse module keywords")
                return lower(d,kind,self.classes[target.name]["forward"],target.fields,args)
            return self.method(target,"forward",args,kw)
        check(isinstance(target,Layer), "unknown call "+fn)
        if target.kind=="RotaryEmbedding":
            return d.rotary(args[1] if len(args)==2 else kw["position_ids"])
        if target.kind=="attention":
            check(len(args)==5 and args[0] is env["self"], "attention receiver")
            if target.args==("grouped",):
                groups = d.cfg["num_attention_heads"]//d.cfg["num_key_value_heads"]
                check(args[0].fields.get("num_key_value_groups")==groups, "key/value group count")
            self.inference_flags({k:kw.pop(k) for k in ("position_ids","use_cache") if k in kw})
            return d.attention(*args[1:],**kw)
        x, = args
        if target.kind=="SelectiveScan":
            check(target.kw["layer_idx"]*2==len(d.state) and set(kw)=={"cache","attention_mask"}
                  and kw["cache"] is d and kw["attention_mask"]==d.mask,"selective cache or mask")
            return d.layer(target.kind,target.path,target.args,target.kw,x)
        check(not kw, "unexpected layer keywords")
        if target.kind in ("gelu","silu"):
            return d.g.point(target.kind,x)
        return d.layer(target.kind,target.path,target.args,target.kw,x)

    def inference_flags(self, flags):
        expected = dict(use_cache=True, position_ids=self.d.pos.view((1,1)))
        check(all(k in expected and v==expected[k] for k,v in flags.items()), "inference flags")

    def tensor_method(self, x, name, args, kw):
        if self.d.selective and x.dtype=="float32":
            if name=="float" and not args and not kw: return x
            if name=="to" and ((args==("float32",) and not kw) or
                               (not args and kw=={"dtype":"float32"})): return x
        check(name == "chunk" or not kw, "tensor keywords")
        if name=="size" and not args: return x.shape
        if name in ("view","reshape"):
            shape = args[0] if len(args)==1 and isinstance(args[0],tuple) else args
            check(shape.count(-1)<=1, "inferred shape")
            return x.view(tuple(x.count//-prod(shape) if i==-1 else i for i in shape))
        if name=="transpose":
            axes = list(range(len(x.shape)))
            a,b = args
            axes[a],axes[b] = axes[b],axes[a]
            return self.d.g.permute(x,axes)
        if name=="contiguous" and not args: return x
        if name=="chunk":
            count, = args
            check(kw==dict(dim=-1) and count>0 and x.shape[-1]%count==0,"chunk")
            n = x.shape[-1]//count
            return tuple(self.d.g.emit("split",[x],(*x.shape[:-1],n),None,
                        axis=len(x.shape)-1,start=i*n) for i in range(count))
        raise ValueError("unsupported tensor method "+name)
