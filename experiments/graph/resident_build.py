"""E330–331. Emit state bindings by slot identity and verify upstream on each step."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import DynamicCache

from ir import check
from memory import padded
from route_native import ROOT,deploy,reference,compare
from routing import direct_products
from cache_links import discover,tensors
from discover_state import fixture,first_input
from unroll import unroll


def bindings(program,links,steps):
    check(1<=steps<=64 and links and len(set(links.values()))==len(links),"link arity")
    stride = 0
    fields = {}
    for name in links:
        x = program.inputs["0/"+name]
        fields[name] = stride
        stride += padded(x.size)
    check(2*(steps+1)*stride<=8<<30,"private budget")
    table = {}
    for name,key in links.items():
        x = program.inputs["0/"+name]
        table[x.slot] = fields[name]
        for t in range(steps):
            y = program.outputs[f"{t}/{key}"]
            check((x.shape,x.dtype)==(y.shape,y.dtype) and y.slot not in table,"state layout or alias")
            table[y.slot] = (t+1)*stride+fields[name]
    # Reused arena offsets can identify different logical values. Annotate
    # individual operands before any reuse, instead of matching offsets.
    rows = []
    for _,args,y,_ in program.calls:
        row = [table.get(v.slot,-1) for v in args]+[-1]*(4-len(args))+[table.get(y.slot,-1)]
        rows.append(row)
    check(len({r[4] for r in rows if r[4]>=0})==steps*len(links),"state producers")
    incoming = [int(v.slot in table) for v in program.inputs.values()]
    saved = [table.get(v.slot,-1) for v in program.outputs.values()]
    check(sum(incoming)==len(links) and sum(i>=0 for i in saved)==steps*len(links),"state exposure")
    return stride,incoming,saved,rows


def link(root,program,links,steps):
    stride,incoming,saved,rows = bindings(program,links,steps)
    def array(xs):
        return "{"+",".join(map(str,xs))+"}"
    code = [f"constexpr unsigned steps={steps};",f"constexpr size_t stride={stride};",
            f"constexpr bool privateInput[]={array(incoming)};",
            f"constexpr long saved[]={array(saved)};",
            "constexpr long locations[][5]="+array(array(row) for row in rows)+";",
            "static_assert(size(inputs)==size(privateInput) && size(outputs)==size(saved) && size(calls)==size(locations));"]
    (root/"resident.inc").write_text("\n".join(code)+"\n")
    meta = json.loads((root/"manifest.json").read_text())
    spec = dict(steps=steps,stride=stride,links=links,inputs=[v for j,v in enumerate(meta["inputs"]) if not incoming[j]],
                outputs=[dict(v,state=saved[j]>=0) for j,v in enumerate(meta["outputs"])])
    (root/"resident.json").write_text(json.dumps(spec,indent=2)+"\n")
    binary = root/"resident"
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-ffp-contract=off","-fobjc-arc",
                    "-framework","Metal","-framework","Foundation","-iquote",root,
                    Path(__file__).with_name("resident.mm"),"-o",binary],check=True,timeout=120)
    deps = subprocess.check_output(["otool","-L",binary],text=True).lower()
    check(not any(k in deps for k in ("libtorch","libpython","mlx.","coreml","accelerate.framework",
                                      "onnxruntime")) and b"newLibraryWithSource:" not in binary.read_bytes(),
          "runtime dependency")
    print("resident",hashlib.sha256(binary.read_bytes()).hexdigest(),"stride",stride,"links",links)
    return spec


def oracle(layer,cfg,locations,xs):
    cache = DynamicCache(config=cfg)
    result = []
    for x in xs:
        y = layer(torch.from_numpy(x),position_embeddings=None,cache=cache)
        values = tensors(cache)
        state = {name:values[path].numpy().copy() for name,path in locations.items()}
        result.append((y.numpy().copy(),state))
    return result


def verify(root,tmp,name,layer,cfg,width,paths,spec):
    rng = np.random.default_rng(330)
    xs = rng.normal(0,.09,(6,1,1,width)).astype("<f4")
    refs = oracle(layer,cfg,paths,xs)
    gold = reference(tmp,[xs]) if name=="qwen" else None
    check(len(xs)%spec["steps"]==0,"sequence")
    import struct
    wire = b"".join(struct.pack("<II",0,int(t==0))+xs[t:t+spec["steps"]].tobytes()
                    for t in range(0,len(xs),spec["steps"]))
    p = subprocess.run([(root/"resident").resolve(),"observe"],input=wire,capture_output=True,
                       cwd="/",timeout=120)
    log = p.stderr.decode()
    print(log.strip())
    check(not p.returncode and "commands=2 waits=2" in log,"observed commands")
    at = 0
    for t,(y,states) in enumerate(refs):
        actual = {}
        for v in spec["outputs"]:
            step,key = v["name"].split("/")
            if int(step)!=t%spec["steps"]:
                continue
            actual[key] = np.frombuffer(p.stdout[at:at+v["bytes"]],
                                        dtype=v["dtype"]).reshape(v["shape"])
            at += v["bytes"]
        by_field = {paths[n][1]:actual[k] for n,k in spec["links"].items()}
        output, = [val for key,val in actual.items() if key not in spec["links"].values() and key!="routes"]
        errors = []
        for a,b in [(output,y)]+[(actual[key],states[n]) for n,key in spec["links"].items()]:
            check(a.shape==b.shape and a.dtype==b.dtype,"shape or type")
            if b.dtype==np.int64:
                check(np.array_equal(a,b) and int(a)==t+1,"position")
            else:
                norm = np.linalg.norm(b.astype(float))
                err = np.linalg.norm(a.astype(float)-b)/max(norm,1e-12)
                errors.append(float(err))
        print(name,t,"upstream relative L2",*errors,"counter",t+1)
        check(len(errors)==3 and all(e<1e-4 for e in errors),"upstream mismatch")
        if gold is not None:
            # Only the independent three-row reference requires a layout conversion.
            row = (output,by_field["conv_states"][:,:,-3:],by_field["recurrent_states"],actual["routes"])
            print("FP64",t,"IDs",*row[-1][0],"relative L2",*compare(row,gold[0,t]))
    check(at==len(p.stdout),"response size")


@torch.no_grad()
def build_one(name):
    layer,cfg,weights,width = fixture(name)
    print(name,type(layer).__name__,width)
    g,paths,links,_ = discover(layer,cfg,first_input(width))
    routes = [y for op,_,y,_ in g.calls if op=="topk_indices"]
    if routes:
        route, = routes
        g.outputs["routes"] = route
    program = unroll(direct_products(g),3,links)
    with tempfile.TemporaryDirectory(dir=ROOT) as d:
        tmp = Path(d)
        if weights:
            save_file(weights,tmp/"block.safetensors")
        root = Path(tempfile.mkdtemp(dir=ROOT,prefix="resident-"+name+"-"))/"image"
        deploy(program,root,tmp if weights else None,archive=True)
        spec = link(root,program,links,3)
        verify(root,tmp,name,layer,cfg,width,paths,spec)
    print("verified",name,root.name)
    return root


if __name__=="__main__":
    roots = {name:build_one(name) for name in ("olmo","qwen")}
    for name,root in roots.items():
        (ROOT/("resident-"+name)).write_text(str(root.resolve())+"\n")
    print("PASS both archived layers, every state vs upstream, Qwen4 FP64 routes")
