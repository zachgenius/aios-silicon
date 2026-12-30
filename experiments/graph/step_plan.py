"""Discover candidate feedback programs, track projections and reject broken rewrites."""
from collections import Counter
from dataclasses import replace
import json
import torch

from step_ir import collapse,simplify,normalization,validate
from sequence_plan import capture,original
from tile_build import CONTROL
from ir import check


def programs(g,links,slots):
    for parallel in (False,True):
        units,token,logits=collapse(g,links,parallel)
        validate(g,units)
        yield ("column" if parallel else "ordered"),units,token,logits
    compact=simplify(g,units)
    validate(g,compact)
    merged=normalization(g,compact,slots)
    validate(g,merged)
    yield "merged",merged,token,logits


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    g,links=capture(original())
    slots=json.loads((CONTROL/"memory.json").read_text())["slots"]
    print("input",len(g.calls),dict(Counter(c[0] for c in g.calls)))
    for key,units,_,_ in programs(g,links,slots):
        print(key,"commands",len(units)+2,dict(Counter(u.kind for u in units)))
        matrices=[u.inputs[1] for u in units if u.kind=="linear"]
        check(all(slots[x.slot]["storage"]=="bf16" for x in matrices),"projection type")
        print("matrix count",len(matrices),"logical bytes",sum(slots[x.slot]["bytes"] for x in matrices))
        i=next(j for j,u in enumerate(units) if u.kind=="column")
        j=next(j for j,u in enumerate(units) if u.kind=="linear")
        u=units[i]
        for invalid in (units[:i]+units[i+1:],units+[u],units[:j]+units[j+1:],
                        units[:i]+[replace(u,inputs=u.outputs)]+units[i+1:],units[:-1]):
            try:
                validate(g,invalid)
            except ValueError as exc:
                print("rejected",exc)
                continue
            raise AssertionError("malformed program")
    print("PASS single-step analysis")


if __name__=="__main__":
    main()
