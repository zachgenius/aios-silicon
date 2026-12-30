"""E341. Compile the acyclic part across rows and order each feedback component."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import torch
from transformers import StaticCache

from cache_links import discover
from dense_graph import archive_kernels
from emit import MATH,build
from hybrid_build import Forward
from hybrid_groups import groups,verify,test
from hybrid_original import original,SOURCE
from hybrid_schedule import schedule,emit_schedule
from ir import TYPES,check,MAX_BYTES
from memory import padded,place
from readers import STORAGE,readers
from resident_build import bindings
from unroll import unroll

BASE = Path("build/capture")
CONTROL = Path((BASE/"hybrid-planned").read_text().strip())


def arrange(g,links,width,*,feedback=False):
    check(width in (2,4),"tile width")
    carry = {g.inputs["0/"+n].slot:g.outputs["0/"+k].slot for n,k in links.items()}
    logits = next(v for k,v in g.outputs.items() if k[2:] not in links.values())
    keep,_ = schedule(g,[g.outputs["0/"+k] for k in links.values()],logits)
    if feedback:
        keep = [True]*len(g.calls)
    blocks,free = groups(g,carry,keep)
    order = [(t,i) for block in blocks for t in range(width) for i in block]
    peak = verify(g,carry,keep,order,width,free)
    calls = [(i,None if i in free else t) for t,i in order if t==0 or i not in free]
    check(len(calls)+2<=8192,"tile dispatch bound")
    stride,_,_,locations = bindings(g,links,1)
    state = {}
    for j,(_,args,out,_) in enumerate(g.calls):
        for k,v in [*enumerate(args),(4,out)]:
            off = locations[j][k]
            if off>=0:
                check(state.setdefault(v.slot,off)==off,"private binding")
    check(set(state)==set(carry)|set(carry.values()),"state coverage")
    for x,y in carry.items():
        check(state[x]+stride==state[y] and state[y]+g.values[y].size<=2*stride,"state stride")
    token, = [x for x in g.inputs.values() if x.slot not in state]
    check(token.dtype=="int64" and token.count==1,"token input")
    # Reserve one equally strided row pack per logical intermediate. Holding
    # each pack from first write to last read also covers serial consumers.
    spans = {token.slot:(-1,-1)}
    for j,(i,t) in enumerate(calls):
        _,args,out,_ = g.calls[i]
        for v in args:
            if v.slot in state or v.slot in g.constants:
                continue
            check(v.slot in spans,"temporary read before write")
            spans[v.slot] = (spans[v.slot][0],j)
        if out.slot not in state:
            spans[out.slot] = (spans.get(out.slot,(j,j))[0],j)
    if feedback:
        # Scores survive through the final comparison. Keep the four rows
        # clear of scalar inputs and outputs during state recovery.
        check(logits.slot in spans and logits.dtype=="float32","group scores")
        spans[logits.slot] = (spans[logits.slot][0],len(calls))
    sizes = {k:width*padded(g.values[k].size) for k in spans}
    used,offsets = place(spans,sizes,sorted(spans,key=lambda k:(-sizes[k],k)))
    active = []
    for k,(lo,hi) in sorted(spans.items(),key=lambda x:x[1]):
        active = [q for q in active if spans[q][1]>=lo]
        check(0<=offsets[k]<=used-sizes[k] and offsets[k]%256==0 and all(
              offsets[q]+sizes[q]<=offsets[k] or offsets[k]+sizes[k]<=offsets[q] for q in active),
              "overlapping row packs")
        active.append(k)
    print("width",width,"tensor calls",len(calls),"grouped",len(free),"live peak",peak,
          "packed workspace",used,"private stride",stride)
    return calls,stride,state,token,used,offsets


def shared_projection(width,k,rows,xstride,ystride,*,masked=False):
    # Reuse a weight vector in registers without changing the reduction
    # across the 32 lanes or the order of the FP32 multiply-adds.
    init = "".join(f"float4 z{r}=0;" for r in range(width))
    def active(r):
        return f"!done[{r}]&&" if masked else ""
    update = "".join((f"if(!done[{r}])" if masked else "")+
                     f"z{r}=fma(x[{r*xstride//16}+j],v,z{r});" for r in range(width))
    finish = "".join(f"float r{r}=simd_sum((z{r}.x+z{r}.y)+(z{r}.z+z{r}.w));"
                     f"if({active(r)}!lane)o[{r*ystride//4}+q]=r{r};" for r in range(width))
    return f"""uint q=gid/32,lane=gid%32;
        device const ushort4* w=reinterpret_cast<device const ushort4*>(b.p)+q*{k//4};
        device const float4* x=reinterpret_cast<device const float4*>(a);
        {init}
        for(uint j=lane;j<{k//4};j+=32){{
            float4 v=as_type<float4>(uint4(w[j])<<16);
            {update}
        }}
        {finish}"""


def kernel(g,width,slots,i,pitches,irregular):
    op,args,y,body = g.calls[i]
    params,decl = [],[]
    for j,v in [*enumerate(args),(4,y)]:
        fmt = slots[v.slot]["storage"]
        typ,reader = STORAGE.get(fmt,(TYPES[v.dtype],None))
        var = "abcdo"[j]
        params.append(f"device {typ}* ptr{var} [[buffer({j})]]")
        if reader:
            check(v.slot in g.constants,"packed activation")
            decl.append(f"{reader} {var}{{ptr{var}}};")
        else:
            delta = f"+tileRow*{pitches[j]//(v.size//v.count)}" if pitches[j] else ""
            if j in irregular:
                step = v.size//v.count
                check(all(x%step==0 for x in irregular[j]),"cache alignment")
                delta = "+("+"".join(f"tileRow=={r}?{x//step}u:" for r,x in enumerate(irregular[j]))+"0u)"
            decl.append(f"device {typ}* {var}=ptr{var}{delta};")
    params += ["device atomic_uint* err [[buffer(5)]]","uint gid [[thread_position_in_grid]]"]
    threads = width*y.count
    if op=="linear" and slots[args[1].slot]["storage"]=="bf16":
        a,b = args
        rows,k = b.shape
        check(not irregular and a.count==k and a.dtype==y.dtype=="float32" and y.count==rows and
              k%128==0 and pitches[0]%16==0 and not pitches[1],"shared matrix layout")
        prefix = "constexpr uint tileRow=0;"
        body = shared_projection(width,k,rows,pitches[0],pitches[4])
        threads = rows*32
    else:
        prefix = f"uint tileRow=gid/{y.count},i=gid%{y.count};"
    check(0<threads<2**32,"tile thread count")
    return "("+",".join(params)+"){"+prefix+"".join(decl)+"{"+body+"}}",threads


def compile_tile(g,links,width,compact=False,*,feedback=False):
    root = Path(tempfile.mkdtemp(dir=BASE,prefix=f"tile{width}-")).resolve()
    for f in CONTROL.iterdir():
        if f.suffix in (".archive",".metallib",".inc",".bin",".json"):
            (root/f.name).symlink_to(f)
    plan = json.loads((root/"memory.json").read_text())
    slots = plan["slots"]
    calls,stride,state,token,used,offsets = arrange(g,links,width,feedback=feedback)
    if feedback:
        check(width in (2,4) and not compact,"feedback width")
        logits = next(v for k,v in g.outputs.items() if k[2:] not in links.values())
        offsets[logits.slot] = max(used,plan["arena_bytes"]-plan["constant_bytes"])
        used = offsets[logits.slot]+width*padded(logits.size)
    check(plan["constant_bytes"]+used<=MAX_BYTES,"workspace budget")
    check((width+1)*stride<=MAX_BYTES,"state budget")
    banks = width+1+int(feedback)
    check(banks*stride<=MAX_BYTES,"parity state budget")
    remap = {}
    copy = f"state[i]=state[i+{width*stride//16}];"
    if compact:
        from tile_storage import compact_layout
        remap,copy = compact_layout(g,calls,state,stride,width)
        banks = 2
    def operand(x,t):
        if x.slot in g.constants:
            return (0,slots[x.slot]["offset"],0)
        if x.slot in state:
            loc = state[x.slot]+t*stride
            return (1,remap[loc] if compact else loc,stride)
        pitch = padded(x.size)
        return (0,plan["constant_bytes"]+offsets[x.slot]+t*pitch,pitch)

    kernels,ops = {},[]
    count = Counter()
    def add(src):
        return kernels.setdefault(src,len(kernels))
    for i,t in calls:
        op,args,y,_ = g.calls[i]
        operands = [(0,0,0)]*5
        irregular = {}
        for j,v in [*enumerate(args),(4,y)]:
            operands[j] = operand(v,t or 0)
            kind,off,pitch = operands[j]
            cap = banks*stride if kind else plan["constant_bytes"]+used
            if kind and compact and t is None:
                locs = [operand(v,row)[1] for row in range(width)]
                check(max(locs)+v.size<=cap,"cache row bounds")
                off = min(locs)
                irregular[j] = [loc-off for loc in locs]
                pitch = 0
                operands[j] = (kind,off,pitch)
            check(off+(width-1 if t is None else 0)*pitch+slots[v.slot]["bytes"]<=cap,"row bounds")
        kid,threads = -1,0
        if t is None:
            src,threads = kernel(g,width,slots,i,[p for _,_,p in operands],irregular)
            kid = add(src)
            count[op] += 1
        else:
            check(op!="linear","serial projection requires a separate implementation")
        mask = sum(kind<<j for j,(kind,_,_) in enumerate(operands))
        addresses = ",".join(str(off) for _,off,_ in operands)
        ops.append(f"{{{i},{kid},{threads},{mask},{{{addresses}}}}}")
    if feedback:
        from verify_build import emit_verifier
        return emit_verifier(root,kernels,ops,count,stride,used,len(g.calls)+2,
                             plan["constant_bytes"]+offsets[token.slot],padded(token.size),
                             plan["constant_bytes"]+offsets[logits.slot],padded(logits.size),logits.count,width)
    # Read the same prompt tape as the single-row path. Prepare known IDs,
    # then return only the last recurrence to bank zero for the next tile.
    tape = Path(__file__).with_name("replay.hpp").read_text().split('R"MSL(',1)[1]
    layout = tape[tape.index("struct Tape"):tape.index("kernel void choose")]
    setup = add(f"""(device Tape* t [[buffer(0)]],device long* ids [[buffer(1)]],
        device atomic_uint* err [[buffer(5)]],uint i [[thread_position_in_grid]]){{
        if(!t->seen || t->count || t->seen+{width}>t->n){{bad(err);return;}}
        ids[i*{padded(token.size)//8}]=t->prompt[t->seen-1+i];
    }}""")
    finish = add(f"""(device Tape* t [[buffer(0)]],device uint2* ranges [[buffer(1)]],
        device long* token [[buffer(2)]],device uint4* state [[buffer(3)]],
        device atomic_uint* err [[buffer(5)]],uint i [[thread_position_in_grid]]){{
        {copy}
        if(i==0){{
            if(!t->seen || t->count || t->seen+{width}>t->n || t->enabled+{width}>64){{bad(err);return;}}
            for(uint r=0;r<{width};++r)ranges[t->enabled+r]=uint2(0,t->commands);
            t->enabled+={width};t->seen+={width};*token=t->prompt[t->seen-1];
        }}
    }}""")
    msl = ["#include <metal_stdlib>\nusing namespace metal;\n",
        "inline void bad(device atomic_uint* e){atomic_store_explicit(e,1u,memory_order_relaxed);}",
        MATH,readers(True)+layout]
    msl += [f"kernel void k{idx}"+src for src,idx in kernels.items()]
    print("tile",width,"kernels",len(kernels),"operators",dict(count),flush=True)
    archives = archive_kernels(root,msl,name_prefix="tile",indirect=True)
    header = f"""constexpr unsigned width={width},banks={banks},finishThreads={1 if compact else stride//16},nPipes={len(kernels)},setup={setup},finish={finish};
constexpr size_t workspace={used},tokenOffset={plan["constant_bytes"]+offsets[token.slot]};
static_assert(stride=={stride} && stride%16==0 && width%2==0);
constexpr TileCall code[]={{""" + ",\n".join(ops)+"};\n"
    (root/"tile.inc").write_text(header)
    meta = dict(width=width,archives=archives,source=sha256(header.encode()).hexdigest(),
                state_bytes=banks*stride,workspace=used,dispatches=len(ops)+2)
    (root/"tile.json").write_text(json.dumps(meta,indent=2)+"\n")
    print("emitted",width,root,"header",meta["source"],"dispatches",meta["dispatches"])
    return root


@torch.no_grad()
def main(*,compact=False,feedback=False,feedback_width=4):
    torch.set_num_threads(4)
    test()
    model = original()
    cfg = model.config
    g,_,links,_ = discover(Forward(model),cfg,torch.tensor([[7]]),other=torch.tensor([[8]]),
        cache=StaticCache(config=cfg,max_cache_len=64),ordered=True,visible=cfg.num_hidden_layers+2)
    g = unroll(g,1,links)
    with tempfile.TemporaryDirectory(dir=BASE) as d:
        tmp = Path(d)/"image"
        build(g,tmp,SOURCE,archive=True,resident_replay=True)
        emit_schedule(tmp,g,links)
        for name in ("schedule.inc","graph.inc","memory.json"):
            check((tmp/name).read_bytes()==(CONTROL/name).read_bytes(),"E340 drift "+name)
        for f in tmp.glob("*.metallib"):
            check(f.read_bytes()==(CONTROL/f.name).read_bytes(),"E340 library drift")
        print("matched planned schedule, original constants, layouts and all Metal libraries")
    if feedback:
        root = compile_tile(g,links,feedback_width,feedback=True)
        (BASE/("verify-two" if feedback_width==2 else "verify-four")).write_text(str(root)+"\n")
        return
    for width in ((4,) if compact else (2,4)):
        root = compile_tile(g,links,width,compact)
        suffix = "compact" if compact else "candidate"
        (BASE/f"tile{width}-{suffix}").write_text(str(root)+"\n")
    print("PASS compact archive build" if compact else "PASS width 2 and 4 archive builds")


if __name__=="__main__":
    main()
