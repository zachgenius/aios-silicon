"""Exercise helper substitutions in a real local definition without running model code."""
import argparse
import ast
import copy
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"experiments"/"freestanding"))
from decoder_graph import canonical, describe, sources
from source_reader import Reader, Decoder


def variants(tree):
    functions = {n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
    for cls in tree.body:
        if isinstance(cls,ast.ClassDef) and cls.name.endswith(("RMSNorm","RotaryEmbedding")):
            functions[cls.name] = next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=="forward")
    for name, fn in functions.items():
        if not (name.endswith(("RMSNorm","RotaryEmbedding")) or name in
                ("rotate_half","apply_rotary_pos_emb","repeat_kv","eager_attention_forward")):
            continue
        old = fn.body
        fn.body = [ast.Expr(ast.Constant("alternative documentation")), *old]
        if ast.get_docstring(ast.Module(body=old,type_ignores=[])) is not None:
            fn.body.pop(1)
        yield name+" docs", True
        fn.body = old
        names = {n.id for n in ast.walk(fn) if isinstance(n,ast.Name) and isinstance(n.ctx,ast.Store)}
        names -= {a.arg for a in fn.args.args}
        if names:
            fn.body = copy.deepcopy(old)
            for n in ast.walk(fn):
                if isinstance(n,ast.Name) and n.id in names:
                    n.id = "temp_"+n.id
            yield name+" locals", True
            fn.body = old
        if name.endswith("RMSNorm"):
            power = next(x for x in ast.walk(fn) if isinstance(x,ast.Call)
                         and isinstance(x.func,ast.Attribute) and x.func.attr=="pow")
            args = power.args
            power.func.attr, power.args = "square", []
            yield "equivalent square", True
            power.func.attr, power.args = "pow", [ast.Constant(3)]
            yield "cube in RMS", False
            power.args = args
        if name.endswith("RotaryEmbedding"):
            ret = fn.body[-1].value
            ret.elts.reverse()
            yield "swapped sine and cosine", False
            ret.elts.reverse()
        if name=="apply_rotary_pos_emb":
            default = fn.args.defaults[-1]
            fn.args.defaults[-1] = ast.Constant(2)
            yield "changed broadcast axis", False
            fn.args.defaults[-1] = default
        if name=="eager_attention_forward":
            mask = next(x for x in fn.body if isinstance(x,ast.If))
            pos = fn.body.index(mask)
            fn.body.pop(pos)
            yield "missing attention mask", False
            fn.body.insert(pos,mask)
            test = mask.test
            mask.test = ast.UnaryOp(ast.Not(),test)
            yield "inverted mask condition", False
            mask.test = test
            kw = next(x for x in ast.walk(fn) if isinstance(x,ast.keyword) and x.arg=="dim")
            axis, kw.value = kw.value, ast.Constant(1)
            yield "wrong softmax axis", False
            kw.value = axis
            a,b = fn.args.args[1:3]
            a.arg,b.arg = b.arg,a.arg
            yield "swapped query and key parameters", False
            a.arg,b.arg = b.arg,a.arg
        if name in ("rotate_half","repeat_kv","eager_attention_forward","apply_rotary_pos_emb"):
            ret = fn.body[-1]
            value = ret.value
            ret.value = ast.Name(fn.args.args[0].arg,ast.Load())
            yield name+" bypass", False
            ret.value = value


def sparse_variants(tree):
    # Mutations of the reviewed external definition. Never import or execute it.
    text=ast.unparse(tree)
    conditional="if self.norm_topk_prob:" in text
    family="Qwen2Moe" if conditional else "Mixtral"
    normalize="router_top_value /= router_top_value.sum(dim=-1, keepdim=True)"
    axis="router_logits, dtype=torch.float, dim=-1" if conditional else "router_logits.float(), dim=-1"
    for old,new,valid in (
        (family+"Experts","Channels",True),
        (family+"TopKRouter","Choose",True),
        ("router_top_value","selected",True),
        ("token_idx","row_number",True),
        (axis,axis.replace("dim=-1","dim=0"),False),
        (normalize,"pass" if conditional else "",False),
        ("router_scores, router_indices","router_indices, router_scores",False),
        ("gate, up =","up, gate =",False),
        ("top_k_weights[token_idx, top_k_pos, None]","top_k_weights[top_k_pos, token_idx, None]",False),
        ("index_add_(0, token_idx","index_add_(1, token_idx",False),
        ("return final_hidden_states","return torch.zeros_like(hidden_states)",False),
        (("selected_experts, routing_weights)" if conditional else "top_k_index, top_k_weights)"),
         ("routing_weights, selected_experts)" if conditional else "top_k_weights, top_k_index)"),False),
    ):
        if old not in text:
            raise ValueError(f"missing variant target {old}")
        tree.body=ast.parse(text.replace(old,new)).body
        yield old, valid
    if conditional:
        for old,new in (
            ("if self.norm_topk_prob:", "if not self.norm_topk_prob:"),
            ("router_top_value.to(router_logits.dtype)", "router_top_value.to(torch.float16)"),
            ("router_top_value.sum(dim=-1", "router_top_value.sum(dim=0"),
        ):
            if old not in text:
                raise ValueError(f"missing variant target {old}")
            tree.body=ast.parse(text.replace(old,new)).body
            yield old, False


def review(source, definition, capacity, sparse=False):
    tree = ast.parse(definition.read_bytes())
    origin = sources(source)
    def capture():
        g,refs = Reader(ast.unparse(ast.fix_missing_locations(tree)),Decoder(source,origin,capacity)).read()
        return canonical(describe(g,origin,capacity,refs))
    control = capture()
    failed = []
    accepted = rejected = 0
    for label, valid in (sparse_variants if sparse else variants)(tree):
        if valid:
            accepted += 1
        else:
            rejected += 1
        try:
            exact = capture()==control
        except ValueError as exc:
            reasons=("unreviewed Router","unreviewed ExpertBank","mismatched expert routes") if sparse else (
                "unreviewed operator definition",)
            ok = not valid and any(reason in str(exc) for reason in reasons)
            result = str(exc)
        else:
            ok = valid and exact
            result = "same graph" if exact else "changed graph"
        print("PASS" if ok else "FAIL",label,result,flush=True)
        if not ok:
            failed.append(label)
    if not accepted or not rejected:
        raise ValueError("missing variant coverage")
    print("variants",accepted,"equivalent",rejected,"incompatible")
    if sources(source)!=origin:
        raise ValueError("source changed during review")
    if failed:
        raise ValueError(f"unexpected helper behavior {failed}")


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("source",type=Path)
    cli.add_argument("definition",type=Path)
    cli.add_argument("--capacity",type=int,required=True)
    cli.add_argument("--sparse",action="store_true")
    args = cli.parse_args()
    review(args.source,args.definition,args.capacity,args.sparse)
