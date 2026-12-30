"""Bounded inlining for tensor expressions in the supplied source file.

Construct signatures from syntax. No import, annotation evaluation, execution
of Python defaults, or dynamic function lookup is needed.
"""
import ast
from inspect import Parameter, Signature

from ir import Value, check


def literal(node):
    check(isinstance(node,ast.Constant) and type(node.value) in (int,float,bool),
          "helper requires literal numeric or boolean defaults")
    return node.value


def signature(fn):
    args=fn.args
    check(not fn.decorator_list and not args.vararg and not args.kwarg
          and not getattr(fn,"type_params",()),"unsupported helper signature")
    first=args.posonlyargs+args.args
    defaults=[None]*(len(first)-len(args.defaults))+args.defaults+args.kw_defaults
    kinds=([Parameter.POSITIONAL_ONLY]*len(args.posonlyargs)
           +[Parameter.POSITIONAL_OR_KEYWORD]*len(args.args)
           +[Parameter.KEYWORD_ONLY]*len(args.kwonlyargs))
    return Signature([Parameter(arg.arg,kind,default=Parameter.empty if d is None else literal(d))
                      for arg,kind,d in zip(first+args.kwonlyargs,kinds,defaults,strict=True)])


def prepare(fn,available):
    """Validate the entire body, including both arms of static expressions."""
    sig=signature(fn)
    visible=set(sig.parameters)
    body=fn.body
    if body and isinstance(body[0],ast.Expr) and isinstance(body[0].value,ast.Constant) and isinstance(body[0].value.value,str):
        body=body[1:]
    check(body and isinstance(body[-1],ast.Return) and body[-1].value is not None,
          "helper needs a final result")
    locals_=set(visible)
    for stmt in body[:-1]:
        check(isinstance(stmt,ast.Assign) and len(stmt.targets)==1 and isinstance(stmt.targets[0],ast.Name),
              "helper allows only local assignments")
        locals_.add(stmt.targets[0].id)
    for stmt in body:
        for node in ast.walk(stmt.value):
            if isinstance(node,ast.Call):
                check(isinstance(node.func,ast.Name) and node.func.id in available
                      and node.func.id not in locals_ and all(k.arg is not None for k in node.keywords),
                      "unsupported nested helper call")
            elif isinstance(node,ast.Name):
                check(node.id in visible or (node.id in available and node.id not in locals_),
                      "helper free variable or unbound local")
            elif isinstance(node,ast.Constant):
                literal(node)
            else:
                check(isinstance(node,(ast.Load,ast.BinOp,ast.Add,ast.Mult,ast.Div,ast.IfExp,ast.keyword)),
                      "unsupported helper expression")
        if isinstance(stmt,ast.Assign):
            visible.add(stmt.targets[0].id)
    return sig,body


class Helpers:
    def __init__(self,tree):
        self.functions={}
        self.prepared={}
        self.stack=[]
        ambiguous=set()
        for stmt in tree.body:
            if isinstance(stmt,ast.FunctionDef):
                if stmt.name in self.functions:
                    ambiguous.add(stmt.name)
                self.functions[stmt.name]=stmt
            elif isinstance(stmt,(ast.ClassDef,ast.AsyncFunctionDef)):
                ambiguous.add(stmt.name)
            elif isinstance(stmt,(ast.Import,ast.ImportFrom)):
                ambiguous.update(a.asname or a.name.split(".")[0] for a in stmt.names)
            else:
                # Conditional definitions and imports can also replace a
                # module binding without introducing a Name(Store) node.
                for n in ast.walk(stmt):
                    if isinstance(n,ast.Name) and isinstance(n.ctx,(ast.Store,ast.Del)):
                        ambiguous.add(n.id)
                    elif isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):
                        ambiguous.add(n.name)
                    elif isinstance(n,ast.alias):
                        ambiguous.add(n.asname or n.name.split(".")[0])
                    elif isinstance(n,(ast.ExceptHandler,ast.MatchAs,ast.MatchStar)) and n.name:
                        ambiguous.add(n.name)
                    elif isinstance(n,ast.MatchMapping) and n.rest:
                        ambiguous.add(n.rest)
        self.available=self.functions.keys()-ambiguous

    def inline(self,name,args,kw,reader):
        check(name in self.available,"ambiguous helper binding")
        check(name not in self.stack and len(self.stack)<16,"recursive or deep helper")
        if name not in self.prepared:
            self.prepared[name]=prepare(self.functions[name],self.available)
        sig,body=self.prepared[name]
        try:
            bound=sig.bind(*args,**kw)
        except TypeError as exc:
            raise ValueError(f"helper arguments for {name}: {exc}") from exc
        bound.apply_defaults()
        check(all(isinstance(v,Value) or type(v) in (int,float,bool) for v in bound.arguments.values()),
              "helper inputs must be tensors or scalars")
        self.stack.append(name)
        try:
            result=reader.block(body,dict(bound.arguments))
            check(isinstance(result,Value),"helper must return a tensor")
            return result
        finally:
            self.stack.pop()
