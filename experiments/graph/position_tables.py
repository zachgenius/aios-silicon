"""Compile pure position-dependent trigonometry into bounded FP32 tables."""
from math import prod
import torch
from torch.fx.node import map_arg
from ir import check

# Restrict evaluation to shape-preserving indexing and simple arithmetic
# seen in position expressions. Unrecognized dataflow stays in the graph.
OPS={"_to_copy","unsqueeze","squeeze","view","reshape","expand","slice",
     "transpose","permute","clone","detach","alias","matmul","bmm","mul",
     "add","sub","div","cat","cos","sin"}


@torch.no_grad()
def prepare(ep,capacity):
    check(2<=capacity<=64,"position table capacity")
    nodes=list(ep.graph.nodes)
    specs=iter(ep.graph_signature.input_specs)
    constants={}
    position=None
    eligible=set()
    dependent=set()
    tables={}
    total=0
    for node in nodes:
        if node.op=="placeholder":
            spec=next(specs)
            if spec.kind.name=="USER_INPUT":
                if spec.arg.name=="position":
                    position=node
                    dependent.add(node)
                    eligible.add(node)
            elif spec.kind.name in ("BUFFER","PARAMETER","CONSTANT_TENSOR"):
                constants[node]=(ep.state_dict if spec.target in ep.state_dict else ep.constants)[spec.target]
                eligible.add(node)
            continue
        if node.op!="call_function" or not isinstance(node.target,torch._ops.OpOverload):
            continue
        op=str(node.target).split(".")[1]
        if (node.target.namespace!="aten" or node.target._schema.is_mutable or op not in OPS
                or not eligible.issuperset(node.all_input_nodes)):
            continue
        meta=node.meta["val"]
        if not isinstance(meta,torch.Tensor) or prod(meta.shape)>65536:
            continue
        eligible.add(node)
        if dependent.isdisjoint(node.all_input_nodes):
            continue
        dependent.add(node)
        if op in ("cos","sin") and meta.dtype==torch.float32:
            total+=capacity*meta.numel()*4
            check(total<=1<<20,"position table budget")
            tables[node]=[]
    check(position is not None,"missing step position")
    # Compute only ancestors of selected results. Never read token, cache or mask.
    needed=set(tables)
    dead=set()
    for node in reversed(nodes):
        if node in needed:
            needed.update(node.all_input_nodes)
        if node.op=="call_function" and node not in tables and node in needed:
            if all(u in tables or u in dead or str(u.target).startswith("aten._assert_tensor_metadata.")
                   for u in node.users):
                dead.add(node)
    expr=[n for n in nodes if n.op=="call_function" and n in needed]
    for i in range(capacity):
        env={**constants,position:torch.tensor([i],dtype=torch.int64)}
        for node in expr:
            args,kw=map_arg((node.args,node.kwargs),env.__getitem__)
            env[node]=node.target(*args,**kw)
        for node,rows in tables.items():
            rows.append(env[node].reshape(-1))
    print("position tables",len(tables),"bytes",total,"expression nodes removed",len(dead))
    return {n:torch.stack(rows).numpy() for n,rows in tables.items()},dead
