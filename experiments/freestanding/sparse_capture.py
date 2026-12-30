"""Prove an inference-time top-k router and an expert scatter loop by dataflow."""
import ast
from dataclasses import dataclass

from ir import check
from operator_contracts import ARG, FLOAT, TRUE, Flow, field, pair, term
from sparse_ops import expert_matrices


@dataclass(frozen=True)
class Parameter:
    path: str
    shape: tuple


@dataclass(frozen=True)
class Selection:
    source: object
    routes: object
    experts: int
    role: str


def classify(fn):
    # Only a dispatch hint. Validate the complete operation before lowering.
    if fn:
        calls = {ast.unparse(n.func) for n in ast.walk(fn) if isinstance(n,ast.Call)}
        if any(name.endswith(".topk") for name in calls):
            return "Router"
        if calls.intersection(("torch.nn.functional.one_hot","F.one_hot","nn.functional.one_hot")):
            return "ExpertBank"


def index(x,i):
    return term("index",x,i)


def router_contract(result,choice,x,w,h,conditional,normalize):
    """Check projection, selection domain and scaling independently."""
    check(choice is not None and result.op=="sequence","router output")
    logits,weights,ids=result.args
    projected=[term("linear",arg,w) for arg in (x,term("reshape",x,-1,h))]
    check(logits in projected+[term("float",v) for v in projected],"router projection")
    selected=choice.args[0]
    check(choice==term("topk",selected,choice.args[1],dim=-1)
          and ids==index(choice,1),"selection axis or indices")
    values=index(choice,0)
    if getattr(weights,"args",()) and weights in (term("type_as",weights.args[0],x),
                   term("to",weights.args[0],field(logits,"dtype"))):
        weights=weights.args[0]
    if selected==logits:
        check(not conditional and weights==term("softmax",values,dim=-1),
              "expected softmax over selected logits")
        return "top_experts"
    check(selected in (term("softmax",logits,dtype=FLOAT,dim=-1),
                       term("softmax",term("float",logits),dim=-1)),
          "expected full router softmax")
    check(weights==term("div",values,term("sum",values,dim=-1,keepdim=TRUE)),
          "selected probability normalization")
    return "top_probabilities" if normalize else "select_probabilities"


class SparseFlow(Flow):
    functions = {"torch.topk":"topk","torch.softmax":"softmax","torch.zeros_like":"zeros","torch.where":"where",
                 "torch.greater":"greater",
                 **{prefix+"."+fn:fn for prefix in ("nn.functional","torch.nn.functional","F")
                    for fn in ("softmax","linear","one_hot","silu")}}
    methods = {name:name for name in ("float","to","sum","permute","chunk","nonzero",
                                      "reshape","index_add_","type_as","topk","softmax")}

    def __init__(self, kind, fn, fields):
        super().__init__(kind,fn)
        self.fields = fields
        self.params = [p for p in fields.values() if isinstance(p,Parameter)]
        self.scatter = None
        self.loop = None
        self.k = None
        self.choice = None
        self.normalize = True
        self.conditional = False
        for node in ast.walk(fn):
            if isinstance(node,(ast.arg,ast.Name)):
                check((node.arg if isinstance(node,ast.arg) else node.id)!="F" or
                      (isinstance(node,ast.Name) and isinstance(node.ctx,ast.Load)), "shadowed functional API")

    def expr(self,x):
        if isinstance(x,ast.Attribute) and isinstance(x.value,ast.Name) and self.env.get(x.value.id)==ARG[0]:
            v = self.fields[x.attr]
            check(isinstance(v,Parameter) or type(v) is int,"sparse parameter or dimension")
            return v
        if isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute):
            obj=x.func.value
            if isinstance(obj,ast.Name) and self.env.get(obj.id)==ARG[0]:
                check(getattr(self.fields[x.func.attr],"kind",None)=="silu" and
                      len(x.args)==1 and not x.keywords,"expert activation")
                return term("silu",self.expr(x.args[0]))
        v=super().expr(x)
        if isinstance(x,ast.Call) and v.op in ("topk","where","chunk"):
            if v.op=="topk":
                check(self.k is None and len(v.args)==2 and type(v.args[1]) is int
                      and 1<=v.args[1]<=min(self.experts,8),"router selection width")
                self.k=v.args[1]
                self.choice=v
            return pair(index(v,0),index(v,1))
        return v

    def statements(self,body):
        for node in body:
            if isinstance(node,ast.If) and self.name=="Router":
                test=node.test
                check(not self.conditional and not node.orelse and len(node.body)==1
                      and isinstance(node.body[0],ast.AugAssign) and isinstance(test,ast.Attribute)
                      and self.expr(test.value)==ARG[0] and type(self.fields[test.attr]) is bool,
                      "static router normalization flag")
                self.conditional=True
                self.normalize=self.fields[test.attr]
                # Validate the division even if disabled by this checkpoint.
                self.statements(node.body)
            elif isinstance(node,ast.AugAssign):
                check(self.name=="Router" and isinstance(node.op,ast.Div) and
                      isinstance(node.target,ast.Name),"router normalization")
                self.bind(node.target,term("div",self.expr(node.target),self.expr(node.value)))
            elif isinstance(node,ast.With):
                item,=node.items
                check(item.optional_vars is None and ast.unparse(item.context_expr)=="torch.no_grad()"
                      and all(isinstance(s,ast.Assign) for s in node.body),"expert mask scope")
                self.statements(node.body)
            elif isinstance(node,ast.For):
                check(self.name=="ExpertBank" and not self.loop and not node.orelse and
                      isinstance(node.target,ast.Name),"expert loop")
                check(not any(isinstance(t,ast.Name) and isinstance(t.ctx,ast.Store)
                              and t.id in self.env for t in ast.walk(node)), "loop shadows captured input")
                self.loop=self.expr(node.iter)
                self.captured=tuple(self.env.values())
                self.bind(node.target,term("hit"))
                for s in node.body[:-1]:
                    if isinstance(s,ast.If):
                        t=s.test
                        check(not s.orelse and len(s.body)==1 and isinstance(s.body[0],ast.Continue)
                              and isinstance(t,ast.Compare) and len(t.ops)==1 and isinstance(t.ops[0],ast.Eq)
                              and self.expr(t.left)==index(term("hit"),0)
                              and self.expr(t.comparators[0])==self.experts,"expert sentinel")
                    else:
                        check(isinstance(s,ast.Assign),"expert loop statement")
                        self.statements([s])
                last=node.body[-1]
                check(isinstance(last,ast.Expr),"expert accumulation")
                self.scatter=self.expr(last.value)
            else:
                super().statements([node])

    def recognize(self,fn,h):
        # Infer both dimensions from the parameter declarations and the top-k call.
        e=self.params[0].shape[0]
        check(type(e) is int and 1<=e<=256,"sparse expert count")
        self.experts=e
        body=fn.body[1:] if ast.get_docstring(fn) is not None else fn.body
        check(body and isinstance(body[-1],ast.Return),"sparse return")
        self.statements(body[:-1])
        result=self.expr(body[-1].value)
        check(not self.pending,"unused sparse statement")
        _,x,ids,weights=ARG[:4]
        if self.name=="Router":
            w,=self.params
            check(w.shape==(e,h),"router shape")
            self.route_op=router_contract(result,self.choice,x,w,h,self.conditional,self.normalize)
            return w
        check(len(self.params)==2 and self.loop is not None and isinstance(body[-2],ast.For)
              and any(result is v for v in self.captured),"expert parameters or accumulator")
        up,down=sorted(self.params,key=lambda p:p.shape[1]*p.shape[2],reverse=True)
        f=down.shape[-1]
        check(up.shape==(e,2*f,h) and down.shape==(e,h,f),"expert matrix geometry")
        one=term("one_hot",ids,num_classes=term("add",e,1))
        mask=term("permute",one,2,1,0)
        hits=term("nonzero",term("greater",term("sum",mask,dim=pair(-1,-2)),0))
        expert=index(term("hit"),0)
        where=term("where",index(mask,expert))
        rank,token=index(where,0),index(where,1)
        packed=term("linear",index(x,token),index(up,expert))
        halves=term("chunk",packed,2,dim=-1)
        activated=term("mul",term("silu",index(halves,0)),index(halves,1))
        value=term("linear",activated,index(down,expert))
        weighted=term("mul",value,index(weights,pair(token,rank,None)))
        dest=term("zeros",x)
        scatter=term("index_add_",dest,0,token,term("to",weighted,field(dest,"dtype")))
        check(self.loop==hits and self.scatter==scatter and result==dest
              and self.scatter.args[0] is result,"expert gather/weight/scatter dataflow")
        return up,down


def lower(d,kind,fn,fields,args):
    h=d.cfg["hidden_size"]
    check(len(args)==(1 if kind=="Router" else 3),"sparse module arguments")
    x=args[0]
    check(x.shape==(1,h),"single-token sparse block")
    try:
        flow=SparseFlow(kind,fn,fields)
        params=flow.recognize(fn,h)
        e,k=flow.experts,flow.k
    except (ValueError,KeyError,IndexError,TypeError,AttributeError) as exc:
        raise ValueError(f"unreviewed {kind} dataflow ({exc})") from exc
    g=d.g
    if kind=="Router":
        w=d.weight(d.expert_path(params.path),params.shape)
        logits=g.matmul(x,w,linear=True)
        domain=(logits.view((1,1,e)) if flow.route_op=="top_experts"
                else g.reduce("softmax",logits,-1))
        routes=g.emit(flow.route_op,[domain],(k,2),None)
        return logits,Selection(x,routes,e,"weights"),Selection(x,routes,e,"ids")
    _,ids,weights=args
    check(isinstance(ids,Selection) and ids.role=="ids" and ids.experts==e and ids.source==x
          and weights==Selection(x,ids.routes,e,"weights"),"mismatched expert routes")
    up,down=params
    gate=d.expert_weight(up.path,up.shape,"gate_up")
    output=d.expert_weight(down.path,down.shape,"down")
    return expert_matrices(g,x.view((1,1,h)),ids.routes,gate,output).view(x.shape)
