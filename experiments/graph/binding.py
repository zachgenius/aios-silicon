"""Derive causal attention instructions from the same graph as the ordinary kernels."""
from pathlib import Path
import json
import numpy as np
from ir import check
from compiler import import_graph
from step import prompt_graph
from window_plan import describe
from optimize import fuse
from indexed import lower
from state import transition
from memory import layout
from storage import preserve


def capture(source,task,tile,*,short=None):
    import torch
    check(tile in (64,128,256,512),"tile")
    seed=np.array([[1]],dtype=np.int64)
    step,model=import_graph(source,dict(input_ids=seed),task,tile,window=True)
    cfg=model.config
    check(not getattr(cfg,"sliding_window",None) and not getattr(cfg,"rope_scaling",None),
          "requires dense causal attention with fixed positions")
    with torch.no_grad():
        pre=prompt_graph(model,dict(input_ids=torch.from_numpy(seed)),tile,tile,window=True)
        if short is not None:
            check((tile,short) in ((256,64),(512,256)),"unsupported prompt schedules")
            aux=prompt_graph(model,dict(input_ids=torch.from_numpy(seed)),short,short,window=True)
    result=step,pre,int(cfg.max_position_embeddings)
    return result if short is None else (*result,aux)


def instructions(g,codes,rows,plan):
    # Every state use must be redirected. No ordinary kernel can refer to a
    # bounded mask or to the temporary state banks from the captured graph.
    pairs=transition(g,g.inputs["mask"].shape[-1],rows,window=True)
    forbidden=set(pairs)|set(pairs.values())|{g.inputs["mask"].slot}
    output=[]
    links=[]
    i=0
    while i<len(codes):
        op,x,y=codes[i]
        kind,args,out,_=g.calls[i]
        if op==1:
            check([a for a,_,_ in codes[i:i+5]]==[1,1,2,3,4],"unpaired state")
            k,v,q,s,p=g.calls[i:i+5]
            a,b=codes[i][1],codes[i+1][1]
            check(a!=b and (a,b)==(codes[i+2][1],codes[i+4][1]) and
                  k[2].slot==q[1][1].slot and v[2].slot==p[1][1].slot and
                  [list(pairs)[j] for j in (a,b)]==[k[2].slot,v[2].slot],"state identity")
            check(all(t.slot not in forbidden and plan["slots"][t.slot]["storage"]=="float32"
                      for t in (k[1][2],v[1][2],q[1][0],s[1][1],p[2])),"attention storage")
            # The merge writes only after every query and scale read. Earlier
            # graph outputs may alias the destination in the shared arena.
            links.append((a,b))
            output.append(("Attention",i,a,b))
            i+=5
        else:
            check(op in (0,5,6) and not any(t.slot in forbidden for t in (*args,out)),"escaping state")
            output.append(("Last" if op==6 else "CallGraph",i,0,0))
            i+=1
    check(sorted(i for link in links for i in link)==list(range(len(pairs))),"incomplete state")
    if rows>1:check(sum(op=="Last" for op,*_ in output)==1,"unsupported final selection")
    return links,output


def analyze(raw,rows,source,plan=None):
    g=lower(fuse(raw),window=True)
    if plan is None:
        packed=preserve(g,source)
        pairs=transition(g,g.inputs["mask"].shape[-1],rows,window=True)
        plan=layout(g,{k:(fmt,a.nbytes) for k,(fmt,a) in packed.items()},True,pairs)
    geom,codes=describe(raw,rows,plan,bound=True)
    links,ops=instructions(g,codes,rows,plan)
    return dict(geometry=geom,links=links,ops=ops)


def bind(step,pre,limit,source,root=None):
    tile=pre.inputs["position"].count
    def one(g,n,prefix):
        plan=json.loads((root/(prefix+"memory.json")).read_text()) if root else None
        return analyze(g,n,source,plan)
    a=one(step,1,"")
    b=one(pre,tile,"prefill-")
    check(a["geometry"]==b["geometry"] and a["links"]==b["links"],"incompatible attention state")
    heads,kv,dim,states=a["geometry"]
    cap=min(limit,32768+63)
    check(tile<=cap and 0<dim<=256 and states*kv*dim*cap*4<=8<<30,"cache budget")
    fast=dim==128 and heads==2*kv
    scratch=heads*tile*(dim+2)*((cap+511)//512)*4 if fast else heads*tile*dim*4
    check(scratch<=544<<20,"scratch limit")
    print("bindings",heads,kv,dim,states,"tile",tile,"capacity",cap,"cache",states*kv*dim*cap*4,
          "scratch",scratch,"paired",fast,"instructions",len(a["ops"]),len(b["ops"]))
    return dict(heads=heads,kv=kv,dim=dim,states=states,capacity=cap,tile=tile,paired=fast,
                links=a["links"],step=a["ops"],prompt=b["ops"])


def schedule(ops,products,product,query):
    check(product in (64,128) and query in (32,256),"launch width")
    eligible={p["call"] for p in products if p["storage"]=="bf16" and p["tile"]==32 and
              not p["inner_tail"] and not p["scalar_outputs"] and not p["bias"]}
    rows=[]
    for op,i,k,v in ops:
        group=query if op=="Attention" else product if i in eligible else 128
        rows.append("{%s,%d,%d,%d,%d}"%(op,i,k,v,group))
    return ",".join(rows)


def link_host(root,binding,meta,product=128,query=32):
    import subprocess,hashlib
    here=Path(__file__).resolve().parent
    code=[]
    for key in ("heads","kv","dim","states","capacity","tile"):
        code.append(f"constexpr unsigned {key}={binding[key]};")
    code.append(f'constexpr bool paired={int(binding["paired"])};')
    for label in ("step","prompt"):
        products=meta["prefill"]["dense"] if label=="prompt" else []
        rows=schedule(binding[label],products,product,query)
        code.append("constexpr Instruction "+label+"Plan[]={"+rows+"};")
    if "short" in binding:
        extra=binding["short"]
        rows=schedule(extra["ops"],extra["dense"],product,query)
        code+=["#define AIOS_SHORT_PROMPT 1",f'constexpr unsigned shortRows={extra["width"]};',
               "constexpr Instruction shortPlan[]={"+rows+"};"]
    (root/"binding.inc").write_text("\n".join(code)+"\n")

    exe=root/"window"
    subprocess.run(["xcrun","clang++","-std=c++20","-fobjc-arc","-O2","-ffp-contract=off",
                    "-Wl,-dead_strip","-framework","Foundation","-framework","Metal","-iquote",root,
                    here/"bound.mm","-o",exe],timeout=120,check=True)
    raw=exe.read_bytes()
    check(b"newLibraryWithSource:" not in raw and b"kernel void " not in raw,"runtime Metal source")
    libs=subprocess.check_output(["otool","-L",exe]).lower()
    check(not any(v in libs for v in (b"libtorch",b"libpython",b"accelerate.framework",b"coreml",b"mlx.",
                                       b"onnxruntime")),"runtime dependency")
    return hashlib.sha256(raw).hexdigest()


def validate_shared(binding,meta,part,desc):
    check(meta["weights_sha256"]==part["weights_sha256"] and
          meta["memory"]["constant_bytes"]==part["memory"]["constant_bytes"],"short weight mismatch")
    check(desc["geometry"]==tuple(binding[k] for k in ("heads","kv","dim","states")) and
          desc["links"]==binding["links"],"short KV mapping")
    check(part["outputs"][0]==meta["outputs"][0] and
          part["inputs"][0]["dtype"]==meta["inputs"][0]["dtype"],"short IO contract")


def add_short(root,source,meta,binding,graph):
    from emit import build
    import tempfile
    width=graph.inputs["position"].count
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        stage=Path(tmp)/"image"
        build(graph,stage,source,context=width,opt="dense",window=True,archive=True,component=True)
        part=json.loads((stage/"manifest.json").read_text())
        plan=json.loads((stage/"memory.json").read_text())
        desc=analyze(graph,width,source,plan)
        validate_shared(binding,meta,part,desc)
        # Only import code and metadata. The verified temporary constant
        # image is discarded with the staging directory.
        for j in range(part["kernels"]):
            for ext in ("archive","metallib"):
                (stage/f"prefill{j}.{ext}").rename(root/f"short{j}.{ext}")
        (stage/"graph.inc").rename(root/"short.inc")
        (stage/"memory.json").rename(root/"short-memory.json")
        binding["short"]=dict(width=width,ops=desc["ops"],dense=part["dense"],
                              archives=part["archives"],memory=part["memory"])
        print("shared",width,len(desc["ops"]),"kernels",part["kernels"],"constants",part["weights_sha256"])


def compile_image(source,task,tile,root,*,short=None):
    from emit import build
    import sys
    sys.path.append(str(Path(__file__).resolve().parents[1]/"isa"))
    from causal_pack import compile_one,save
    from probes import digest
    here=Path(__file__).resolve().parent
    isa=here.parent/"isa"
    # Retain the same 256-row matrix/step cutoff for 257..287 etc.
    if tile==512 and short is None:short=256
    step,pre,limit,*aux=capture(source,task,tile,short=short)
    build(step,root,source,context=tile,opt="dense",prompt=pre,window=True,archive=True)
    binding=bind(step,pre,limit,source,root)
    archives={}
    def add(name,src):
        raw=compile_one(src)
        save(root,name,raw)
        archives[name]=digest(raw)
    src=(here/"bound.metal").read_text()
    add("copyRow",src)
    add("feed","#define FEED\n"+src)
    add("append",(isa/"join_cache.metal").read_text())
    choose=(here/"replay.hpp").read_text().split('R"MSL(',1)[1].split(')MSL"',1)[0]
    guard="if(t->seen<t->n) return;"
    check(choose.count(guard)==1,"selection contract")
    choose=choose.replace(guard,"if(t->count && t->output[t->count-1]==t->eos)return;")
    add("pick",choose.replace("kernel void choose(","kernel void probe("))
    if binding["paired"]:
        single=(isa/"single.metal").read_text()
        add("one","#define CACHE float4\n#define WIDTH 16\n"+single)
        add("mergeOne","#define MERGE 1\n"+single)
        add("many","#define R 1\n#define B 2\n#define SPLIT 1\n#define EXP2 1\n"+(isa/"attention.metal").read_text())
        add("mergeMany",(isa/"attention_merge.metal").read_text())
    else:
        add("general",f'#define GENERAL\n#define D {binding["dim"]}\n'+src)
    meta=json.loads((root/"manifest.json").read_text())
    if aux:add_short(root,source,meta,binding,aux[0])
    product,query=128,256 if binding["paired"] and tile>=256 else 32
    binding["launch"]=dict(product=product,query=query)
    worker=link_host(root,binding,meta,product,query)
    meta["binding"]=dict(**binding,worker=worker,archives=archives)
    (root/"manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
    print("built",root/"window",worker,"weights",meta["weights_sha256"],"attention",archives)


if __name__=="__main__":
    import argparse
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("destination",type=Path)
    cli.add_argument("--task",choices=("auto","causal-lm"),default="auto")
    cli.add_argument("--tile",type=int,choices=(64,128,256,512),default=256)
    cli.add_argument("--short-tile",type=int,choices=(64,256),help="64 for --tile 256, automatic 256 for --tile 512")
    args=cli.parse_args()
    compile_image(args.source,args.task,args.tile,args.destination,short=args.short_tile)
