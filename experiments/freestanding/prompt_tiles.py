"""Lower a causal single-position program to a bounded prompt tile."""
from ir import check


def scratch_stride(plan):
    return plan["state_base"]-plan["constant_bytes"]


def tile_layout(g,plan,width):
    """Return lane stride, score offset and start of shared KV storage."""
    from memory import padded
    slots=plan["slots"]
    score=next(iter(g.outputs.values())).slot
    start=plan["constant_bytes"]
    stride=scratch_stride(plan)
    normal=(stride,slots[score]["offset"],start+width*stride)
    if width<16:
        return normal
    # Only the terminal head produces scores. Keep every other slot at its
    # verified relative offset and allocate one score row after all lanes.
    check(g.calls[-1][2].slot==score and "first" in slots[score],"terminal score slot")
    end=max(r["offset"]+padded(r["bytes"]) for i,r in enumerate(slots)
            if i!=score and "first" in r)
    span=end-start
    # Rotate adjacent lanes across cache sets instead of aliasing every 4 KiB.
    if span%4096==0:
        span+=256
    output=start+width*span
    state=output+padded(slots[score]["bytes"])
    return (span,output,state) if state<normal[2] else normal


def stream_stride(plan):
    return scratch_stride(plan)+plan["state_stride"]


def verify_tile(g,pairs):
    # transition() proved that every old bank feeds only its own append.
    # Writing the whole tile ahead of a read is safe only for prefix readers.
    for op,args,out,_ in g.calls:
        for i,v in enumerate(args):
            if v.slot in pairs:
                check(op in ("cache_scores","cache_values","normalized_values") and i==1 and
                      args[2]==g.inputs["position"],"unbounded tile cache read")
        if op=="index_copy":
            check(out.slot in pairs,"unpaired tile write")
        if op=="linear":
            check(args[0].count==args[1].shape[1] and args[0].slot not in g.constants and
                  all(v.slot in g.constants for v in args[1:]),"tile requires a shared linear matrix")


def rotary_runs(g,slots,addr,pointer):
    """Recognize split-half rotation by dataflow, including the optional K append.

    Keep the old memory plan. A shortened lifetime in the original sequence
    can let its final destination overlap a now-live input, so check byte ranges.
    """
    from collections import Counter
    uses=Counter(v.slot for _,args,_,_ in g.calls for v in args)
    uses.update(v.slot for v in g.outputs.values())
    matches={}
    for i,(op,args,_,_) in enumerate(g.calls):
        if op!="mul" or len(args)!=2:
            continue
        ops=g.calls[i:i+7]
        if [r[0] for r in ops]!=["mul","slice","slice","neg","cat","mul","add"]:
            continue
        x,c=args
        if len(x.shape)!=4 or x.shape[0]!=1 or x.shape[2]!=1:
            continue
        _,heads,_,d=x.shape
        base,lo,hi,neg,cat,product,out=[r[2] for r in ops]
        half=(1,heads,1,d//2)
        if d%32 or any(v.shape!=half for v in (lo,hi,neg)) or any(
                v.shape!=x.shape for v in (base,cat,product,out)):
            continue
        if any(uses[v.slot]!=1 for v in (base,lo,hi,neg,cat,product)):
            continue
        if any(g.attrs.get(v.slot)!={"axis":3,"start":start,"step":1}
               for v,start in ((lo,0),(hi,d//2))) or g.attrs.get(cat.slot)!={"axis":3}:
            continue
        s=ops[5][1][1]
        if c.shape!=(1,1,1,d) or s.shape!=c.shape or any(
                slots[v.slot]["storage"]!="float32" for v in (x,c,s)):
            continue
        expected=[(x,),(x,),(hi,),(neg,lo),(cat,s),(base,product)]
        if any(tuple(row[1])!=want for row,want in zip(ops[1:],expected,strict=True)):
            continue
        end=i+6
        dest=out
        params=f"{heads},{d}"
        if i+7<len(g.calls) and uses[out.slot]==1:
            op,args,bank,_=g.calls[i+7]
            if (op=="index_copy" and args[2]==out and args[1]==g.inputs["position"]
                    and g.attrs.get(bank.slot,{}).get("key_block")):
                # typed_ops has checked the layout and transition has proved
                # that the bank aliases only its own input.
                dest=bank
                end+=1
        if any(addr(v)<addr(dest)+dest.size and addr(dest)<addr(v)+v.size for v in (x,c,s)):
            continue
        operands=",".join(pointer(v) for v in (x,c,s,dest))
        if dest==out:
            call=f"        rotate_heads<{params}>({operands});"
        else:
            # One worker owns a head for the whole tile. Adjacent positions
            # share cache lines in the 16-position key layout.
            call=(f"    attention_heads<{heads}>([&](uint h){{uint bad=0;"
                  f"for(uint t=0;t<active && !bad;t++)rotate_heads<1,{d},{bank.shape[2]}>("
                  f"{pointer(x)}+h*{4*d},{pointer(c)},{pointer(s)},{pointer(dest)}+size_t(h)*{bank.shape[2]*4*d},"
                  f"{pointer(args[1])},&bad);if(bad)__atomic_store_n(err,1u,__ATOMIC_RELAXED);}});if(*err)return;")
        matches[i]=(end,call,dest!=out)
    return matches


def terminal_lane(g,slots):
    """After the final attention read only the score lane can be observed."""
    end=max((i for i,(op,*_) in enumerate(g.calls) if op=="normalized_values"),default=-1)
    pure={"linear","add","rms_scale","silu_mul","mul","gelu","layer_norm"}
    outputs={v.slot for v in g.outputs.values()}
    if end<1 or g.calls[end-1][0]!="cache_scores" or end+1>=len(g.calls):
        return None
    for op,_,out,_ in g.calls[end-1:-1]:
        if slots[out.slot].get("persistent") or out.slot in outputs:
            return None
    if all(op in pure for op,*_ in g.calls[end+1:]):
        return end+1


def render_tile(g,plan,pairs,width,names,addr,*,independent=False,verify4=False,projection="standard",shared=False):
    verify_tile(g,pairs)
    stride=stream_stride(plan) if independent else tile_layout(g,plan,width)[0]
    first="first" if independent else "0"
    bound="first+active" if independent else "active"
    slots=plan["slots"]
    def pointer(v,lane="t"):
        off=addr(v)
        if v.slot in g.constants or (not independent and slots[v.slot].get("persistent")):
            return f"m+{off}"
        return f"m+{off}+{lane}*promptStride"

    define="#define AIOS_BATCH4 1" if independent else "#define AIOS_PROMPT_TILE 1"
    signature=("static void batch_step(unsigned char* m,uint* err,uint first,uint active,bool score){"
               if independent else "static void prefill(unsigned char* m,uint* err,uint active,bool score){")
    if projection!="standard":
        check(width==32 and not independent,"register projection schedule")
        define+='\n#ifndef AIOS_ZMM\n#error "register projections require AVX-512F"\n#endif\n#define AIOS_REGISTER_FOLD 1'
    if width>=16 and not independent:
        define+="\n#define AIOS_PROMPT_PHASES 1"
    if verify4:
        define+="\n#define AIOS_VERIFY4 1"
        signature="static void prefill(unsigned char* m,uint* err,uint active,bool score,bool verify=false){"
    lines=[define,f"constexpr uint promptWidth={width};",
           f"constexpr size_t promptStride={stride};",
           '#include "../baremetal/tile.hpp"',
           signature]
    # Merge lane-local work between projections. Finish all cache writes
    # before any lane can read an earlier lane's newly written prefix.
    phases=width>=16 and not independent
    fused=any(op=="normalized_values" for op,_,_,_ in g.calls)
    if shared:
        lines.insert(-1,"#define AIOS_SHARED_PREFILL 1")
        check(width==32 and phases and fused and stride%8==0,"shared attention schedule")
        lines.insert(-1,'#include "../baremetal/shared_attention.hpp"')
        lines.insert(-1,'#ifdef AIOS_PREFILL\n#include "../baremetal/prefill.hpp"\n#endif')
    terminal=terminal_lane(g,slots) if shared else None
    rotations=rotary_runs(g,slots,addr,pointer) if shared else {}
    rotation_end=None
    key_phase=None
    pending=[]
    written=set()
    def lanes(body):
        if body:
            lines.append("    prompt_lanes(m,active,err,[](unsigned char* m,uint t,uint* err){")
            lines.extend(body)
            lines.append("    });if(*err)return;")
    def flush():
        nonlocal key_phase
        if key_phase:
            start,stop,call=key_phase
            lines.append("#ifdef AIOS_ROTARY")
            lanes(pending[:start])
            lines.append(call)
            lanes(pending[stop:])
            lines.append("#else")
        lanes(pending)
        if key_phase:
            lines.append("#endif")
            key_phase=None
        pending.clear()
        written.clear()
    for j,((op,args,out,_),name) in enumerate(zip(g.calls,names,strict=True)):
        if op=="linear" or (j in rotations and written) or any(v.slot in written for v in args):
            flush()
        if terminal is not None and j==terminal-2:
            # All KV appends must finish even on tiles with no requested scores.
            flush()
            lines.extend(["#ifdef AIOS_TRIM","    if(!score)return;","#endif"])
        if j==terminal:
            flush()
            lines.extend(["#ifdef AIOS_TRIM","    const uint t=active-1;"])
            for (_,inputs,result,_),fn in zip(g.calls[j:],names[j:],strict=True):
                src=",".join(pointer(v) for v in inputs)
                dst=pointer(result,"0" if result==g.calls[-1][2] else "t")
                lines.append(f"    {fn}({src},{dst},err);if(*err)return;")
            lines.append("#else")
        if not independent and g.calls[-1][0]=="div" and j==len(g.calls)-2:
            # render() has verified a pure linear projection followed by a
            # scalar division. Both belong to the last live lane. Keep the
            # intermediate in that lane and write the final row to lane zero.
            flush()
            operands=",".join(pointer(v,"(active-1)") for v in (*args,out))
            lines.append(f"    if(score){{{name}({operands},err);if(*err)return;}}")
            continue
        if not independent and j==len(g.calls)-1:
            # Normal prefill only needs one score row. Verification falls
            # through to a shared projection producing a row in each lane.
            # Use the same terminal score address as single-input decode.
            operands=",".join(pointer(v,"(active-1)") for v in args)
            call=f"{name}({operands},{pointer(out,'0')},err);"
            if not verify4:
                lines.append(f"    if(score){call}")
                continue
            lines.append(f"    if(!verify){{if(score){call}return;}}")
        if shared and op in ("cache_scores","normalized_values"):
            # Preserve separate barriers. The allocator can reuse a dead query
            # for the value result, including across different head offsets.
            flush()
            src,bank,pos,*extra=args
            _,banks,capacity,depth=bank.shape
            heads=src.shape[1]
            check(depth%16==0 and depth<=256 and bank.slot in pairs and
                  src.slot not in g.constants and not slots[src.slot].get("persistent") and
                  pos==g.inputs["position"],"shared attention geometry")
            base=f"(h/{heads//banks})*{capacity*depth}"
            key=op=="cache_scores"
            group=4 if key or depth<=64 else 2 if depth<=128 else 1
            routine="shared_scores" if key else "shared_values"
            span=","+str(plan["kv_tile"]) if plan.get("kv_tile") else ""
            optional=""
            if not key:
                scale="1.f"
                if extra:
                    factor,=extra
                    check(factor.slot in g.constants,"shared attention scale")
                    scale={"float32":f"*reinterpret_cast<const float*>(m+{addr(factor)})",
                           "bf16":f"BFloat{{reinterpret_cast<const unsigned short*>(m+{addr(factor)})}}[0]",
                           "fp16":f"Half{{reinterpret_cast<const unsigned short*>(m+{addr(factor)})}}[0]"}[slots[factor.slot]["storage"]]
                optional=","+scale
            lines.append(f"    attention_heads<{heads}>([&](uint h){{"
                         f"{routine}<{depth},{capacity},promptStride/4,{group}{span}>("
                         f"reinterpret_cast<float*>(m+{addr(src)})+h*{depth if key else capacity},"
                         f"reinterpret_cast<const float*>(m+{addr(bank)})+{base},"
                         f"reinterpret_cast<float*>(m+{addr(out)})+h*{capacity if key else depth},"
                         f"reinterpret_cast<const long*>(m+{addr(pos)}),active{optional});}});")
        elif op=="linear":
            n,k=args[1].shape
            if args[1].slot in plan.get("panels",{}):
                striped,distance=plan["panels"][args[1].slot]
                lines.append(f"    panel_project<{n},{k},{str(striped).lower()},{distance}>(active,{pointer(args[0],first)},"
                             f"{pointer(args[1])},{pointer(out,first)});")
                continue
            half=str(slots[args[1].slot]["storage"]=="fp16").lower()
            bias="NoBias{}"
            if len(args)==3:
                fmt=slots[args[2].slot]["storage"]
                p=pointer(args[2])
                if fmt=="float32":
                    bias=f"reinterpret_cast<const float*>({p})"
                else:
                    reader={"fp16":"Half","bf16":"BFloat"}[fmt]
                    bias=f"{reader}{{reinterpret_cast<const unsigned short*>({p})}}"
            guard="if(score)" if j==len(g.calls)-1 else ""
            # E681. Wider row groups reuse more inputs, but revisit
            # weights more often. Select only for large tiled products.
            rows=",4" if fused and n*k>=4*1024*1024 else ""
            # E689. Bound the working set for deep matrices and spread
            # narrow products across workers in two-group panels.
            if projection!="standard":
                rows=",4,2" if n<3072 or k>2048 else ",4,4"
            lines.append(f"    {guard}project<{n},{k},{half}{rows}>(active,{pointer(args[0],first)},"
                         f"{pointer(args[1])},{pointer(out,first)},{bias});")
        else:
            operands=",".join(pointer(v) for v in (*args,out))
            guard="if(*err)return;" if op in ("embedding","index_copy") else ""
            if phases:
                if j in rotations:
                    rotation_end,fused_call,is_key=rotations[j]
                    if is_key:
                        key_start=len(pending)
                    else:
                        pending.extend(["#ifdef AIOS_ROTARY",fused_call,"#else"])
                call=f"        {name}({operands},err);if(*err)return;"
                if (shared and op=="silu_mul" and all(v.shape==out.shape and
                        slots[v.slot]["storage"]=="float32" for v in args)):
                    pending.extend(["#ifdef AIOS_PREFILL",f"        gate_product({operands},{out.count});",
                                    "#else",call,"#endif"])
                else:
                    pending.append(call)
                if j==rotation_end:
                    if is_key:
                        key_phase=(key_start,len(pending),fused_call)
                    else:
                        pending.append("#endif")
                if op=="index_copy":
                    written.add(out.slot)
            else:
                lines.append(f"    for(uint t={first};t<{bound};t++){{{name}({operands},err);{guard}}}")
    flush()
    if terminal is not None:
        lines.append("#endif")
    return lines+["}"]
