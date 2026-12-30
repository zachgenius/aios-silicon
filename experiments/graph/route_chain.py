"""E328. Test direct expert reads and bounded state feedback in one native program."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import torch
import numpy as np
from safetensors.torch import save_file
from capture import capture
from compiler import pack
from ir import check
from route_source import load
from route_native import ROOT,stimuli,reference,oracle,compare,deploy
from routing import direct_products
from unroll import unroll

# E327 recorded each complete step in interleaved A/B order, then B0, A0.
EXPECTED = {"cpu":"c52df0311fbd76487da29654d20b25d0d4d482d2493cc27dfcb82230b68e488d",
            "gpu":"bfb48587fdbb8bf69efdefbcd75544ee0a386c9e6707634537940a244fab2a10"}


def test(root,mode,program,inputs,streams,ref,source):
    wires = []
    for xs in streams:
        data = {f"{t}/hidden":x for t,x in enumerate(xs)}
        data.update({"0/"+k:v.numpy() for k,v in inputs.items() if k!="hidden"})
        wires.append(pack(program,data))
    p = subprocess.run([(root/"run").resolve(),mode],input=wires[0]+wires[1]+wires[0],
                       capture_output=True,cwd="/",timeout=120)
    log = p.stderr.decode()
    print(log[-500:].strip())
    commands = 3 if mode=="gpu" else 0
    check(not p.returncode and f"jobs=3 submissions={commands} waits={commands}" in log and
          (mode!="gpu" or "GPU Apple M3 Max" in log),"execution")
    width = sum(v.size for v in program.outputs.values())
    check(len(p.stdout)==3*width and p.stdout[:width]==p.stdout[-width:],"A/B/A")
    values = list(program.outputs.values())
    blocks = {}
    at = 0
    for r in range(2):
        for t in range(3):
            start = at
            row = []
            for v in values[t*4:t*4+4]:
                row.append(np.frombuffer(p.stdout,v.dtype,v.count,at).reshape(v.shape))
                at += v.size
            blocks[r,t] = p.stdout[start:at]
            print(mode,r,t,"IDs",*row[3][0],"vs FP64",*compare(row,ref[r,t]),
                  "vs upstream",*compare(row,source[r,t]))
    check(at==2*width,"output count")
    order = [(r,t) for t in range(3) for r in range(2)]+[(1,0),(0,0)]
    observed = hashlib.sha256(b"".join(blocks[key] for key in order)).hexdigest()
    print("E327 replay",mode,observed)
    check(observed==EXPECTED[mode],"single-step bits")


@torch.no_grad()
def main():
    model,inputs,weights = load()
    g = capture(model,inputs)
    routes, = [out for op,_,out,_ in g.calls if op=="topk_indices"]
    g.outputs["routes"] = routes
    direct = direct_products(g)
    check(sum(op=="selected_matmul" for op,*_ in direct.calls)==2 and
          not any(op=="index_rows" for op,*_ in direct.calls),"private gather lowering")
    program = unroll(direct,3,{"history":"1","memory":"2"})
    print("identity views removed",len(g.identity_views))
    check(len(program.constants)==len(g.constants) and len(program.calls)==3*len(direct.calls) and
          len(direct.calls)==len(g.calls)-2-len(g.identity_views),
          "shared constants and coverage")
    print("step dispatches",len(g.calls),len(direct.calls),"copies removed bytes per step",
          sum(v.size for op,_,v,_ in g.calls if op=="index_rows"))
    streams = stimuli()
    with tempfile.TemporaryDirectory(dir=ROOT) as d:
        tmp = Path(d)
        ref = reference(tmp,streams)
        source = oracle(model,inputs,streams,ref)
        save_file(weights,tmp/"block.safetensors")
        root = Path(tempfile.mkdtemp(dir=ROOT,prefix="chain-"))/"image"
        deploy(program,root,tmp,archive=True)
        meta = json.loads((root/"manifest.json").read_text())
        check(meta["weights_sha256"]=="ab514f3ea01cedb1555d260b3cd99e1934762d684bb97a30f00cd27583b6232e",
              "weights changed")
        for mode in ("cpu","gpu"):
            test(root,mode,program,inputs,streams,ref,source)
    (ROOT/"route-chain").write_text(str(root.resolve())+"\n")
    print("image",root)
    print("PASS direct products, shared constants, all intermediate states and routes, three steps per command")


if __name__=="__main__":
    main()
