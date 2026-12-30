"""E365. Extend an existing two-position verification image for trajectory audits."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile

from feedback_build import BASE,layout
from hybrid_replay import check,link
from verify_check import image


def commit_source(commands):
    # Stock commit uses a constant group size. Preserve the current ICB
    # length until the final scalar transition in the variable-length probe.
    tape = Path(__file__).with_name("replay.hpp").read_text().split('R"MSL(',1)[1]
    layout = tape[tape.index("struct Tape"):tape.index("kernel void choose")]
    shader = Path(__file__).with_name("verify_build.metal").read_text()
    commit = shader.split("// @commitRows\n")[1].split("// @recover")[0]
    check(commit.count("?groupCommands:")==1,"unexpected commit control")
    return """#include <metal_stdlib>
using namespace metal;
inline void bad(device atomic_uint* e){atomic_store_explicit(e,1u,memory_order_relaxed);}
struct Offer {uint guess[64],path[64],pick[4],latest,take,causal,issued[192];};
""" + layout + f"constant uint verifyWidth=2,scalarCommands={commands};\n" + \
        "kernel void probe"+commit.replace("?groupCommands:","?t->commands:")


def main():
    sys.path.append(str(Path(__file__).resolve().parents[1]/"isa"))
    from causal_pack import compile_one,save
    source = image(2)
    tile = json.loads((source/"tile.json").read_text())
    check(tile["verify"] and tile["width"]==2,"pair verifier required")
    spec,values,_,boundary = layout(source)
    root = Path(tempfile.mkdtemp(dir=BASE,prefix="pair-cost-")).resolve()
    for f in source.iterdir():
        if f.suffix in (".inc",".archive",".metallib",".bin",".json"):
            (root/f.name).symlink_to(f.resolve())
    (root/"feedback.inc").write_text(spec)
    print("source",tile["source"],"layout",sha256(spec.encode()).hexdigest())
    commands = json.loads((source/"manifest.json").read_text())["dispatches"]+2
    programs = {"pairCommit":commit_source(commands)}
    shader = Path(__file__).with_name("feedback_build.metal").read_text()
    for key,step in [("recordY",values),("restoreY",values),("recordX",boundary),("restoreX",boundary)]:
        programs[key] = f"#define STEP {2*step//4}u\n#define {key} 1\n"+shader
    for key,program in programs.items():
        raw = compile_one(program,indirect=True)
        save(root,key,raw)
        print(key,sha256(raw).hexdigest())
    link(root,scheduled=True,audit=True,tile=True,pair_cost=True)
    (BASE/"pair-cost").write_text(str(root)+"\n")
    print("PASS separate diagnostic image",root)


if __name__=="__main__":
    main()
