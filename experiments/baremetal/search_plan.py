"""Compile a finite weighted-sum verifier and a bounded model-ranked search."""
import json

from compare import require


def validate_plan(plan, meta):
    require(isinstance(plan,dict) and set(plan)=={"coefficients","tokens","values","max_nodes"},
            "search plan fields")
    c,t,v = (plan[k] for k in ("coefficients","tokens","values"))
    require(all(isinstance(a,list) for a in (c,t,v)) and 2<=len(c)<=min(6,meta["capacity"])
            and 2<=len(t)==len(v)<=8,"search shape")
    require(all(type(x) is int and 1<=x<=255 for x in c) and
            all(type(x) is int and 0<=x<=255 for x in v),"verifier operands")
    require(all(type(x) is int and 0<=x<meta["vocab"] for x in t) and len(set(t))==len(t),
            "search tokens")
    require(type(plan["max_nodes"]) is int and 1<=plan["max_nodes"]<=64,"search node limit")


def emit(path, out, meta):
    require(path.is_file() and path.stat().st_size<=4096,"expected a small search plan")
    plan = json.loads(path.read_bytes())
    if isinstance(plan,dict) and "symbols" in plan:
        require("tokens" not in plan and (out/"guest-text.json").is_file(),
                "symbolic search requires --guest-text and no numeric tokens")
        symbols = plan.pop("symbols")
        require(isinstance(symbols,list) and all(isinstance(c,str) and len(c)==1 and
                33<=ord(c)<=126 for c in symbols),"expected single printable ASCII symbols without spaces")
        # The compiled ByteLevel contract maps ASCII 33..126 to the same
        # vocabulary glyph. Its one-byte prompts cannot contain a merge.
        vocab = json.loads((out/"tokenizer.json").read_bytes())["model"]["vocab"]
        require(all(c in vocab for c in symbols),"missing search symbol")
        plan["tokens"] = [vocab[c] for c in symbols]
    validate_plan(plan,meta)
    (out/"search.json").write_text(json.dumps(plan,sort_keys=True))
    with (out/"search.h").open("x") as dest:
        c = plan["coefficients"]
        print("#define PLAN_DEPTH",len(c),file=dest)
        print("#define PLAN_WIDTH",len(plan["tokens"]),file=dest)
        print("#define PLAN_LIMIT",plan["max_nodes"],file=dest)
        print("#define PLAN_CONTEXT",meta["capacity"],file=dest)
        for k in ("tokens","values"):
            print("static const unsigned plan_"+k+"[]={"+",".join(map(str,plan[k]))+"};",file=dest)
        score = "+".join(f"{n}u*plan_values[path[{i}]]" for i,n in enumerate(c))
        print("static int verified(const unsigned *path,unsigned goal){return "+score+"==goal;}",file=dest)
