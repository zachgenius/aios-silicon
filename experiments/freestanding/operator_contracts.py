"""Recognize the dataflow of decoder helpers without executing model code.

Arguments are symbols by position. Expand local assignments, retaining operand
order, casts, axes, keywords and the returned values. Only match operations the
native decoder implements. No algebraic reassociation or shape-only matching.
"""
import ast
from dataclasses import dataclass

from ir import check
from axis_proof import prove_product, prove_repeat


@dataclass(frozen=True)
class Term:
    op: str
    args: tuple
    options: tuple


def term(op, *args, **kw):
    return Term(op, args, tuple(sorted(kw.items())))


def field(obj, name):
    return term("field", obj, name)


def pair(*items):
    return term("sequence", *items)


def cat(x, y):
    return term("torch.cat", pair(x,y), dim=-1)


ALL = term("slice",None,None,None)
TRUE = term("bool",1)
FLOAT = term("torch.float32")
PHASE = term("verified_phase")
ARG = [term("arg",i) for i in range(7)]


def contract(name, out):
    """Return a lowering variant only when the returned expression matches."""
    a,b,c,d,e,f,h = ARG
    if name=="rotate_half":
        mid = term("floor",term("index",field(a,"shape"),-1),2)
        first,last = partition(a,mid)
        if out == cat(term("neg",last),first):
            return "half"
    if name=="apply_rotary_pos_emb":
        cos,sin = term("unsqueeze",c,1),term("unsqueeze",d,1)
        def rotate(x):
            return term("add",term("mul",x,cos),term("mul",term("rotate_half",x),sin))
        if out==pair(rotate(a),rotate(b)):
            return "full"
        def partial(x):
            prefix,tail = partition(x,term("index",field(cos,"shape"),-1))
            return cat(rotate(prefix),tail)
        if out==pair(partial(a),partial(b)):
            return "partial"
    if name=="repeat_kv":
        prove_repeat(out,a,b,ALL,rank=4,axis=1)
        return "grouped"
    if name=="eager_attention_forward":
        for variant in ("grouped","plain"):
            def bank(x):
                return term("repeat_kv",x,field(a,"num_key_value_groups")) if variant=="grouped" else x
            dot = term("matmul",b,term("transpose",bank(c),2,3))
            masked = term("add",term("mul",dot,f),e)
            soft = term("softmax",masked,dim=-1,dtype=FLOAT)
            prob = term("to",soft,field(b,"dtype"))
            prob = term("dropout",prob,p=h,training=field(a,"training"))
            value = term("matmul",prob,bank(d))
            if out==pair(term("contiguous",term("transpose",value,1,2)),prob):
                return variant
    if name=="RMSNorm":
        x = term("to",b,FLOAT)
        mean = term("mean",term("square",x),-1,keepdim=TRUE)
        inv = term("torch.rsqrt",term("add",mean,field(a,"variance_epsilon")))
        unit = term("to",term("mul",x,inv),field(b,"dtype"))
        if out==term("mul",field(a,"weight"),unit):
            return "rms"
    if name=="RotaryEmbedding":
        def wave(fn):
            scaled = term("mul",term(fn,cat(PHASE,PHASE)),field(a,"attention_scaling"))
            return term("to",scaled,dtype=field(b,"dtype"))
        if out==pair(wave("cos"),wave("sin")):
            return "rotary"
    raise ValueError("unsupported helper dataflow")


def partition(x, mid):
    def part(lo,hi):
        return term("index",x,pair(Ellipsis,term("slice",lo,hi,None)))
    return part(None,mid),part(mid,None)


FUNCTIONS = {"torch.matmul":"matmul","torch.cat":"torch.cat","torch.rsqrt":"torch.rsqrt",
             "torch.square":"square","torch.cos":"cos","torch.sin":"sin",
             "nn.functional.softmax":"softmax","nn.functional.dropout":"dropout",
             "rotate_half":"rotate_half"}
METHODS = {k:k for k in ("to","float","pow","square","mean","matmul",
           "transpose","contiguous","unsqueeze","expand","reshape","cos","sin","permute")}
RESERVED = {"torch","nn","rotate_half","repeat_kv","maybe_autocast","isinstance","str"}


class Flow:
    functions = FUNCTIONS
    methods = METHODS

    def __init__(self, name, fn, resolve_repeat=None):
        self.name = name
        self.resolve_repeat = resolve_repeat
        if name=="eager_attention_forward":
            self.locals = {n.id for n in ast.walk(fn) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store)}
            self.locals.update(n.arg for n in ast.walk(fn.args) if isinstance(n,ast.arg))
        if name in ("repeat_kv","eager_attention_forward"):
            self.functions = {**self.functions,"torch.repeat_interleave":"repeat_interleave"}
            self.methods = {**self.methods,"repeat_interleave":"repeat_interleave","flatten":"flatten"}
        args = fn.args
        count = {"rotate_half":1, "apply_rotary_pos_emb":5, "repeat_kv":2,
                 "Router":2, "ExpertBank":4, "RMSNorm":2, "RotaryEmbedding":3, "eager_attention_forward":7}[name]
        names = [p.arg for p in args.args]
        check(len(names)==len(set(names))==count and not args.posonlyargs and not args.kwonlyargs
              and not args.vararg and not RESERVED.intersection(names), "helper signature")
        self.env = dict(zip(names,ARG))
        self.pending = set()
        self.work = 0
        if name=="apply_rotary_pos_emb":
            default, = args.defaults
            check(isinstance(default,ast.Constant) and type(default.value) is int and default.value==1,
                  "rotary broadcast axis")
            self.env[names[-1]] = 1
        elif name=="eager_attention_forward":
            check(names[-2:]==["scaling","dropout"] and len(args.defaults)<=1,"attention keywords")
            if args.defaults:
                check(isinstance(args.defaults[0],ast.Constant) and args.defaults[0].value==0., "dropout")
        else:
            check(not args.defaults,"unexpected default")
        if name=="RotaryEmbedding":
            check(names[-1]=="position_ids","position keyword")
        if args.kwarg:
            check(name=="eager_attention_forward" and args.kwarg.arg not in RESERVED
                  and args.kwarg.arg not in self.env, "helper kwargs")
        decorators = {
            "RotaryEmbedding": [("dynamic_rope_update",),("torch.no_grad()","dynamic_rope_update")],
            "apply_rotary_pos_emb": [("use_kernel_forward_from_hub('rotary_pos_emb')",),
                                     ("use_kernel_func_from_hub('rotary_pos_emb')",)]}
        if fn.decorator_list:
            check(tuple(map(ast.unparse,fn.decorator_list)) in decorators.get(name,()), "helper decorator")

    def bind(self, target, value):
        if isinstance(target,ast.Name):
            check(target.id not in RESERVED and target.id not in self.pending,"unused or reserved local")
            self.env[target.id] = value
            self.pending.add(target.id)
        else:
            check(isinstance(target,ast.Tuple) and isinstance(value,Term),"helper unpack")
            if value.op=="sequence":
                fields = value.args
            else:
                check(value==field(ARG[0],"shape") and len(target.elts)==4, "shape unpack")
                fields = [term("index",value,i) for i in range(4)]
            for slot,v in zip(target.elts,fields,strict=True):
                self.bind(slot,v)

    def expr(self, x):
        self.work += 1
        check(self.work<=512, "helper expression limit")
        if isinstance(x,ast.Name):
            self.pending.discard(x.id)
            return self.env[x.id]
        if isinstance(x,ast.Constant):
            if type(x.value) is bool:
                return term("bool",int(x.value))
            check(type(x.value) is int or x.value is None or x.value is Ellipsis, "helper literal")
            return x.value
        if isinstance(x,ast.Tuple):
            return pair(*map(self.expr,x.elts))
        if isinstance(x,ast.Attribute):
            if ast.unparse(x) in ("torch.float","torch.float32"):
                return FLOAT
            return field(self.expr(x.value),x.attr)
        if isinstance(x,ast.Slice):
            return term("slice",*(None if v is None else self.expr(v) for v in (x.lower,x.upper,x.step)))
        if isinstance(x,ast.Subscript):
            return term("index",self.expr(x.value),self.expr(x.slice))
        if isinstance(x,ast.UnaryOp) and isinstance(x.op,ast.USub):
            v = self.expr(x.operand)
            return -v if type(v) is int else term("neg",v)
        if isinstance(x,ast.BinOp):
            op = {ast.Add:"add",ast.Mult:"mul",ast.FloorDiv:"floor",ast.MatMult:"matmul"}[type(x.op)]
            return term(op,self.expr(x.left),self.expr(x.right))
        if isinstance(x,ast.Call):
            if self.name=="eager_attention_forward" and isinstance(x.func,ast.Name):
                # Only a proven head-replication helper may supply an attention bank.
                check(self.resolve_repeat is not None and x.func.id not in self.locals
                      and self.resolve_repeat(x.func.id)=="grouped", "unresolved attention helper")
                op = "repeat_kv"
            else:
                op = self.functions.get(ast.unparse(x.func))
            args = []
            if op is None:
                check(isinstance(x.func,ast.Attribute), "unsupported helper call")
                op = self.methods[x.func.attr]
                args.append(self.expr(x.func.value))
            for arg in x.args:
                if op=="torch.cat" and isinstance(arg,ast.List):
                    args.append(pair(*map(self.expr,arg.elts)))
                else:
                    args.append(self.expr(arg))
            kw = {k.arg:self.expr(k.value) for k in x.keywords}
            check(None not in kw and len(kw)==len(x.keywords), "helper keyword")
            if self.name=="eager_attention_forward" and op=="transpose" and len(args)==3:
                # The attention contract below fixes both operands to rank four.
                for i in (1,2):
                    if type(args[i]) is int and -4 <= args[i] < 0:
                        args[i] += 4
            if op=="pow" and len(args)==2 and args[1]==2 and not kw:
                return term("square",args[0])
            if self.name=="eager_attention_forward" and op=="repeat_interleave":
                check(args and args[0] in (ARG[2],ARG[3]), "attention bank input")
                groups = field(ARG[0],"num_key_value_groups")
                prove_repeat(term(op,*args,**kw),args[0],groups,ALL,rank=4,axis=1)
                return term("repeat_kv",args[0],groups)
            if self.name=="RotaryEmbedding" and op=="torch.cat":
                values, = args
                check(isinstance(values,Term) and values.op=="sequence" and len(values.args)==2,
                      "rotary phase pair")
                inputs = [(ARG[2],("batch","time"),True),
                          (field(ARG[0],"inv_freq"),("frequency",),False)]
                for phase in values.args:
                    prove_product(phase,inputs,("batch","time","frequency"),
                                  device=field(ARG[1],"device"),fp32=FLOAT,full=ALL)
                args = [pair(PHASE,PHASE)]
            return term(op,*args,**kw)
        if self.name=="RotaryEmbedding" and isinstance(x,ast.IfExp):
            # Only the device selector of a disabled autocast context.
            field_name=ast.unparse(x.body)
            check(self.expr(x.body)==field(field(ARG[1],"device"),"type") and
                  ast.unparse(x.test)==f"isinstance({field_name}, str) and {field_name} != 'mps'"
                  and isinstance(x.orelse,ast.Constant) and x.orelse.value=="cpu","cast device")
            return term("device_type")
        raise ValueError("unsupported helper expression")

    def statements(self, body):
        for stmt in body:
            if isinstance(stmt,ast.Assign):
                target, = stmt.targets
                self.bind(target,self.expr(stmt.value))
            elif isinstance(stmt,ast.AnnAssign) and stmt.value is not None:
                self.bind(stmt.target,self.expr(stmt.value))
            elif self.name=="RotaryEmbedding" and isinstance(stmt,ast.With):
                item,=stmt.items
                call=item.context_expr
                check(item.optional_vars is None and isinstance(call,ast.Call)
                      and ast.unparse(call.func)=="maybe_autocast" and not call.args
                      and len(call.keywords)==2 and
                      {k.arg:self.expr(k.value) for k in call.keywords}==
                      {"device_type":term("device_type"),"enabled":term("bool",0)},
                      "expected disabled autocast")
                self.statements(stmt.body)
            elif isinstance(stmt,ast.If) and not stmt.orelse and isinstance(stmt.test,ast.Compare):
                test = stmt.test
                op, = test.ops
                left,right = self.expr(test.left),self.expr(test.comparators[0])
                if self.name=="repeat_kv":
                    ret, = stmt.body
                    check(isinstance(op,ast.Eq) and left==ARG[1] and right==1 and isinstance(ret,ast.Return)
                          and self.expr(ret.value)==ARG[0], "head replication shortcut")
                else:
                    # All decoder calls supply a concrete additive mask.
                    check(self.name=="eager_attention_forward" and isinstance(op,ast.IsNot)
                          and left==ARG[4] and right is None, "mask branch")
                    self.statements(stmt.body)
            else:
                raise ValueError("unsupported helper statement")

    def result(self, fn):
        body = fn.body[1:] if ast.get_docstring(fn) is not None else fn.body
        check(body and isinstance(body[-1],ast.Return),"helper return")
        self.statements(body[:-1])
        out = self.expr(body[-1].value)
        check(not self.pending,"unused helper statements")
        return contract(self.name,out)


def intrinsic(name, fn, *, resolve_repeat=None):
    try:
        return Flow(name,fn,resolve_repeat).result(fn)
    except (KeyError,ValueError,TypeError,IndexError,RecursionError) as e:
        raise ValueError("unreviewed operator definition "+name+" ("+str(e)+")") from e
