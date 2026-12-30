"""Generate repeat-head controls in copies of a trusted local source definition."""
import ast
from itertools import permutations
import json
from pathlib import Path
import sys

FORMS = {
    "inferred": """    b,h,t,d = x.shape
    return x.unsqueeze(-3).expand(-1,h,r,-1,-1).reshape(b,-1,t,d)""",
    "permuted": """    y = x.unsqueeze(1).expand(-1,r,-1,-1,-1)
    return y.transpose(1,2).flatten(1,2)""",
    "interleave": "    return torch.repeat_interleave(x, dim=1, repeats=r)",
    "cycling": """    b,h,t,d = x.shape
    return x[:,None,:,:,:].expand(b,r,h,t,d).reshape(b,h*r,t,d)""",
    "wrong_dim": "    return x.repeat_interleave(r, dim=2)",
    "misplaced": """    b,h,t,d = x.shape
    return x.unsqueeze(3).expand(b,h,t,r,d).reshape(b,h*r,t,d)""",
}


def helper(body):
    return "def repeat_kv(x, r):\n    if r == 1:\n        return x\n"+body+"\n"


def rewrite(path, folder):
    source = path.read_text()
    fn, = [f for f in ast.parse(source).body if isinstance(f,ast.FunctionDef) and f.name=="repeat_kv"]
    lines = source.splitlines(keepends=True)
    folder.mkdir()
    for name,body in FORMS.items():
        text = "".join(lines[:fn.lineno-1])+helper(body)+"".join(lines[fn.end_lineno:])
        (folder/(name+".py")).write_text(text)


def compose(folder):
    """Combine a head view, rotary permutation and residual helper in test copies."""
    source = (folder/"inferred.py").read_text()
    tree = ast.parse(source)
    edits = {}
    for node in ast.walk(tree):
        if not isinstance(node,ast.Assign) or len(node.targets)!=1:
            continue
        dst = node.targets[0]
        if not isinstance(dst,ast.Name):
            continue
        value = node.value
        if (dst.id=="hidden_states" and isinstance(value,ast.BinOp) and
                isinstance(value.op,ast.Add) and isinstance(value.left,ast.Name) and
                value.left.id=="residual"):
            # Preserve the complete update, including any residual multiplier.
            edits[node.lineno] = "combine_rows(residual, change="+ast.unparse(value.right)+")"
        elif dst.id=="freqs" and ast.unparse(value)=="(inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)":
            edits[node.lineno] = ("(position_ids_expanded.permute(2,0,1) * "
                                  "inv_freq_expanded.permute(2,0,1)).permute(1,0,2)")
        else:
            continue
        if node.lineno!=node.end_lineno:
            raise ValueError("expected one-line fixture")
    if len(edits)!=3 or source.count("repeat_kv")!=3 or source.count("eager_attention_forward")!=2:
        raise ValueError("unexpected fixture")
    lines = source.splitlines(keepends=True)
    for number,expr in edits.items():
        lines[number-1] = lines[number-1].split(" = ",1)[0]+" = "+expr+"\n"
    combined = "".join(lines)+"\ndef combine_rows(base, *, change):\n    return base + change\n"
    nested = combined.replace("repeat_kv","group_rows")
    renamed = nested.replace("eager_attention_forward","score_context")
    inline = renamed.replace(helper(FORMS["inferred"]).replace("repeat_kv","group_rows"),"")
    for name in ("key","value"):
        inline = inline.replace(f"group_rows({name}, module.num_key_value_groups)",
                                f"{name}.repeat_interleave(module.num_key_value_groups,dim=1)")
    if "group_rows" in inline or inline.count(".repeat_interleave(module.")!=2:
        raise ValueError("expected two replication sites")
    for name,text in (("combined",combined),("nested",nested),("renamed",renamed),("inline",inline),
                      ("shadow",renamed+"\ngroup_rows = replacement\n"),
                      ("axis",inline.replace("module.num_key_value_groups,dim=1",
                                             "module.num_key_value_groups,dim=2"))):
        (folder/(name+".py")).write_text(text)


def survey():
    """Check all singleton insertions and permutations against actual array reads."""
    import numpy as np
    sys.path[:0] = [str(Path(__file__).resolve().parents[1]/"experiments"/p)
                    for p in ("freestanding","graph")]
    from operator_contracts import intrinsic

    controls = []
    for b,h,t,d,r in ((2,3,5,7,4),(2,2,2,2,2),(1,2,1,3,7),(1,8,3,4,4)):
        x = np.arange(b*h*t*d).reshape(b,h,t,d)
        expected = x[:,np.arange(h*r)//r,:,:]
        controls.append((x,r,expected))
    cases = accepted = same_shape_wrong = 0
    for slot in range(5):
        sizes = ["-1"]*4
        sizes.insert(slot,"r")
        expanded = []
        for x,r,expected in controls:
            shape = list(x.shape)
            shape.insert(slot,r)
            expanded.append((np.broadcast_to(np.expand_dims(x,slot),shape),expected))
        for order in permutations(range(5)):
            view = f"x.unsqueeze({slot}).expand({','.join(sizes)}).permute{order}"
            for merge in ("reshape","flatten"):
                if merge=="reshape":
                    body = f"    b,h,t,d = x.shape\n    return {view}.reshape(b,r*h,t,d)"
                else:
                    body = f"    return {view}.flatten(-4,-3)"
                try:
                    verdict = intrinsic("repeat_kv",ast.parse(helper(body)).body[0])=="grouped"
                except ValueError:
                    verdict = False
                matches = []
                for array,expected in expanded:
                    value = array.transpose(order)
                    shape = value.shape
                    out = value.reshape(expected.shape if merge=="reshape" else
                                        (shape[0],shape[1]*shape[2],shape[3],shape[4]))
                    matches.append(np.array_equal(out,expected))
                if verdict!=all(matches):
                    raise ValueError(f"head order disagreement for {view} {merge} {matches}")
                cases += 1
                accepted += int(verdict)
                same_shape_wrong += int(not matches[1])
    return dict(cases=cases,accepted=accepted,equal_extent_wrong=same_shape_wrong)


if __name__=="__main__":
    if sys.argv[1:]==["--survey"]:
        print(json.dumps(survey(),sort_keys=True))
    elif len(sys.argv)==4 and sys.argv[1]=="--compose":
        rewrite(*map(Path,sys.argv[2:]))
        compose(Path(sys.argv[3]))
    elif len(sys.argv)==3:
        rewrite(*map(Path,sys.argv[1:]))
    else:
        raise SystemExit("usage: check_head_views.py --survey | [--compose] DEFINITION NEW_DIRECTORY")
