"""Derive two RVM score programs from the same checked AOT graph as generation."""
import hashlib
import json
from pathlib import Path

from graph import BIG, require
from lower import BUFFERS, PIPES, header, lower


def derive(g,plan):
    require(g["spec"]==BIG and lower(g,split=plan["split"])==plan,"expected compiled 8B plan")
    head=plan["commands"][plan["head"]]
    node,=(op for op in g["operations"] if op["op"]=="head")
    key,=node["weights"]
    v,width=g["tensors"][key]["shape"]
    require(head["pipe"]=="irMat" and head["constants"]==[width//4,0] and
            head["args"][0]==["weights",g["tensors"][key]["offset"]] and
            head["args"][2]==["logits",0] and width%128==0 and v==g["vocab"],"projection contract")
    # The VM consumes four logits and resumes instead of sampling a token.
    # Both forms share the existing prefix and final normalization.
    w,x,y=(f"{{{BUFFERS.index(name)},{off}}}" for name,off in head["args"])
    return f"""#pragma once
namespace aot {{
inline constexpr unsigned compactCount={plan["head"]+1};
inline constexpr Cmd score4={{{len(PIPES)},1,128,{width//4},{v},{{{w},{x},{y},{{bufProgram,0}},{{bufState,0}}}}}};
static_assert(compactCount==headBegin+1 && compactCount<=scoreCount && scoreCount<=std::size(program));
}}
"""


if __name__=="__main__":
    root=Path("build/aot/8b")
    g=json.loads((root/"graph.json").read_bytes())
    plan=json.loads((root/"plan.json").read_bytes())
    require((root/"schedule.hpp").read_text()==header(plan),"stale generation schedule")
    out=derive(g,plan)
    (root/"score.hpp").write_text(out)
    print("E83",g["source"],"score program",plan["score"],"head rows",g["vocab"],"to",4,
          hashlib.sha256(out.encode()).hexdigest())
    for corrupt in ("shape","binding","prefix"):
        broken=json.loads(json.dumps(plan))
        head=broken["commands"][plan["head"]]
        if corrupt=="shape": head["constants"][0]+=1
        if corrupt=="binding": head["args"][0][1]=0
        if corrupt=="prefix": broken["prefix"]-=1
        try:
            derive(g,broken)
        except ValueError:
            continue
        raise AssertionError(corrupt)
    print("PASS rejected incorrect score dimensions, head binding and range")
