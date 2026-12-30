"""E350. Compile a full multi-row graph followed by device-side prefix commitment."""
from hashlib import sha256
import json
from pathlib import Path

from dense_graph import archive_kernels
from emit import MATH
from ir import check
from readers import readers


def emit_verifier(root,kernels,ops,count,stride,used,serial,token_at,pitch,scores_at,scores_pitch,vocab,width):
    tape = Path(__file__).with_name("replay.hpp").read_text().split('R"MSL(',1)[1]
    layout = tape[tape.index("struct Tape"):tape.index("kernel void choose")]
    # Preserve the stock greedy reducer, including its tie order and error handling.
    reducer = tape[tape.index("    threadgroup float maxima"):tape.index("    if(i==0 && t->count")]
    check(vocab%4==0 and scores_pitch>=4*vocab and stride%16==0 and
          len(ops)+4<=8192 and pitch%8==0,"verification layout")
    constants = f"""constant uint verifyWidth={width},groupCommands={len(ops)+4},scalarCommands={serial},words={stride//16},classes={vocab},
        rowPitch={scores_pitch//4},tokenPitch={pitch//8};
    struct Offer {{uint guess[64],path[64],pick[4],latest,take,causal,issued[192];}};\n"""
    source = Path(__file__).with_suffix(".metal").read_text().replace("/*GREEDY*/",reducer)
    controls = {}
    for fragment in source.split("// @")[1:]:
        name,src = fragment.strip().split("\n",1)
        controls[name] = kernels.setdefault(src,len(kernels))
    check(list(controls)==["setup","chooseRows","commitRows","recover"],"control order")
    parts = ["#include <metal_stdlib>\nusing namespace metal;\n",
             "inline void bad(device atomic_uint* e){atomic_store_explicit(e,1u,memory_order_relaxed);}",
             MATH,readers(True)+layout+constants]
    parts += [f"kernel void k{i}"+src for src,i in kernels.items()]
    print(f"{width}-row verification",len(ops),"tensor dispatches",dict(count),flush=True)
    hashes = archive_kernels(root,parts,name_prefix="tile",indirect=True)
    names = ",".join(f"{name}={v}" for name,v in controls.items())
    header = f"""constexpr unsigned offerWords=327,width={width},banks={width+2},nPipes={len(kernels)},{names};
constexpr size_t workspace={used},tokenOffset={token_at},scoreOffset={scores_at};
static_assert(commands=={serial} && stride=={stride} && vocab=={vocab} && scoreOffset>=arena);
constexpr TileCall code[]={{""" + ",\n".join(ops)+"};\n"
    (root/"tile.inc").write_text(header)
    meta = dict(width=width,verify=True,causal=True,archives=hashes,source=sha256(header.encode()).hexdigest(),
                state_bytes=(width+2)*stride,workspace=used,dispatches=len(ops)+4)
    (root/"tile.json").write_text(json.dumps(meta,indent=2)+"\n")
    print("PASS emitted",root,{k:v for k,v in meta.items() if k!="archives"},"archives",len(hashes))
    return root


if __name__=="__main__":
    from tile_build import main
    main(feedback=True)
