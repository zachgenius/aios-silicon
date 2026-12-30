"""Compile a local dense causal checkpoint to an OS-free CPU image."""
import argparse
import json
from pathlib import Path
import shutil

from build import check,digest,link
from survey import capture,sources
from memory import layout
from state import transition
from storage import preserve
from typed_ops import render


def compile_guest(source,out,capacity=None,*,portable=False,parallel=False,cache_views=False,final_only=False,tile=1,probe=False,batch4=False,verify4=False,
                  draft_screen=False,defer_head=False,frozen=None,attention="standard",projection="standard",feedback_heads=False,kv_tile=0):
    check(not (draft_screen and defer_head),"choose one proposal policy")
    check(not (draft_screen or defer_head) or verify4,"proposals require verify4")
    check(not verify4 or (tile==4 and not batch4 and not probe),"verify4 requires --tile 4")
    check(not batch4 or (not probe and tile==1 and parallel and cache_views and final_only),
          "batch4 requires parallel rows, cache views and final-only, without tiles or probes")
    check(not probe or (tile==1 and parallel),"decode probe requires parallel one-row build")
    check(tile==1 or (tile in (4,8,16,32) and parallel and cache_views and final_only),
          "prompt tiles require parallel rows, cache views and final-only scores")
    check(not parallel or portable,"parallel rows require a portable build")
    check(projection=="standard" or (projection in ("register","zen5") and tile==32 and frozen is not None),
          "register projections require static tile 32 at capture")
    check(not feedback_heads or (parallel and attention=="shared" and tile==32),
          "feedback heads require shared parallel tile 32")
    origin=sources(source)
    check(any(k.endswith(".safetensors") for k in origin),"original checkpoint required")
    print("source",source,origin)
    if frozen is None:
        capacity=512 if capacity is None else capacity
        check(2<=capacity<=512,"guest capacity")
        graph,model=capture(source,capacity)
        del model
    else:
        from decoder_graph import BoundTensor,thaw
        graph,capacity=thaw(frozen,source,origin,capacity)
    rows=graph.inputs["mask"].shape[-1]
    schedule=[v.shape[2] for v in list(graph.inputs.values())[3::2]]
    recurrent="memory_0" in graph.inputs
    state_kind="kv"
    if recurrent:
        state_kind="selective" if any(op=="selective_state" for op,*_ in graph.calls) else "diagonal"
        schedule=[]
    ring=bool(schedule) and min(schedule)<capacity
    if recurrent or any(op in ("top_experts","top_probabilities","select_probabilities") for op,*_ in graph.calls):
        check(tile==1 and not (batch4 or probe), "sequence operators require single-row execution")
    check(not ring or (tile==1 and not batch4), "circular state requires single-row execution")
    pairs=transition(graph,rows,window=True,layer_rows=schedule)
    if cache_views or ring:
        from cache_views import lower_cache_views
        graph=lower_cache_views(graph,pairs)
        pairs=transition(graph,rows,window=True,layer_rows=schedule)
    if attention!="standard":
        check(tile==32 and not ring and frozen is not None,"attention requires static full-cache tile 32")
        from cache_views import lower_attention
        graph=lower_attention(graph,pairs,"fused" if attention=="shared" else attention)
        pairs=transition(graph,rows,window=True,layer_rows=schedule)
    if ring:
        # A circular permutation preserves softmax(QK) V only when the two
        # operands share the permutation and no consumer observes row order.
        from cache_views import check_circular
        check_circular(graph,pairs)
    if frozen is None:
        packed=preserve(graph,source)
    else:
        packed={k:a for k,a in graph.constants.items() if isinstance(a,BoundTensor)}
    plan=layout(graph,{k:(fmt,data.nbytes) for k,(fmt,data) in packed.items()},pairs=pairs)
    # Drop the legacy emitter snippets. The target only consumes typed operations.
    graph.calls=[(op,args,y,None) for op,args,y,_ in graph.calls]
    if projection=="zen5":
        from projection_layout import schedule as projection_panels,write_stripes
        plan["panels"]=projection_panels(graph,packed)
        plan["stripes"]={a[1].slot:a[1].shape for op,a,_,_ in graph.calls
                         if op=="linear" and plan["panels"].get(a[1].slot,(False,))[0]}
    plan["feedback_heads"]=feedback_heads
    automatic=kv_tile=="auto"
    if automatic:
        # The measured long-context profile requires uniform full-size KV
        # banks. Fall back for untested head widths and short contexts.
        depths={v.shape[-1] for v in list(graph.inputs.values())[3:]}
        kv_tile=64 if (feedback_heads and projection=="zen5" and schedule and not ring
                       and capacity>=4096 and depths=={128}) else 0
    if kv_tile:
        # Use the existing head-dispatch proof of disjoint inputs, output
        # and score scratch. The latter holds each normalized row in place.
        check(kv_tile==64 and feedback_heads and projection in ("zen5","register") and
              capacity>=2048 and schedule and all(v.shape[-1] in (64,128) for v in list(graph.inputs.values())[3:]),
              "KV tile requires shared head dispatch, register projections, depth 128 or 64 and capacity >=2048")
        plan["kv_tile"]=kv_tile
    spans=sorted([plan["slots"][key]["offset"],n,k] for key,(n,k) in plan.get("stripes",{}).items())
    program=render(graph,plan,pairs,capacity,projection=projection,shared=attention=="shared",parallel=parallel,final_only=final_only,tile=tile,probe=probe,batch4=batch4,verify4=verify4,
                   draft_screen=draft_screen,defer_head=defer_head)
    scores=next(iter(graph.outputs.values()))
    vocab=scores.shape[-1]
    for op,args,_,_ in graph.calls:
        if op=="embedding" and args[1].slot==graph.inputs["input_ids"].slot:
            check(args[0].shape[0]>=vocab,"embedding range")
    print("slots",plan["formats"],"cache",plan["state_stride"],"scratch",plan["mutable_bytes"])
    args=(plan["constant_bytes"],plan["state_base"],plan["state_stride"],
          plan["slots"][scores.slot]["offset"],scores.size)
    if portable:
        from build import arena_layout
        if tile>1:
            from prompt_tiles import tile_layout
            _,score_offset,state=tile_layout(graph,plan,tile)
            args=(args[0],state,args[2],score_offset,args[4])
        if batch4:
            from prompt_tiles import stream_stride
            stride=stream_stride(plan)
            args=(args[0],args[1],args[2]+3*stride,*args[3:])
        if out is None:
            from build import arena_geometry
            fields=arena_geometry(*args,wide=True)
            check(sources(source)==origin,"source changed during planning")
            return dict(capacity=capacity, feedback_heads=feedback_heads, kv_tile=kv_tile, projection=projection, striped_matrices=len(spans),
                        scheduled_matrices=len(plan.get("panels",{})), attention=attention, layer_rows=schedule, cache_rows=0 if recurrent else min(schedule), cache_bytes=args[2],
                        state_kind=state_kind,
                        cache_tensors=len(pairs), scratch_bytes=args[1]-args[0],
                        constant_bytes=args[0], score_bytes=args[4], arena_bytes=fields["dataBytes"],
                        alignment_bytes=fields["dataBytes"]-args[1]-args[2],
                        parallel=parallel, prefill_tile=tile, calls=len(graph.calls))
    out.mkdir(parents=True,exist_ok=False)
    (out/"program.inc").write_text(program)
    data=out/"data.bin"
    with data.open("xb") as f:
        for key,array in graph.constants.items():
            row=plan["slots"][key]
            f.seek(row["offset"])
            if key in packed:
                array=packed[key][1]
            if key in plan.get("stripes",{}):
                write_stripes(f,array,*plan["stripes"][key])
            else:
                array.tofile(f)
            check(f.tell()==row["offset"]+row["bytes"],"weight span")
        f.truncate(plan["constant_bytes"])
    if portable:
        fields=arena_layout(data,*args,wide=True)
        if batch4:
            fields["batchStride"]=stride
        (out/"layout.h").write_text("".join(f"constexpr size_t {k}={v};\n" for k,v in fields.items()))
        artifacts=("layout.h","data.bin","tokenizer.json")
    else:
        link(out,data,*args)
        artifacts=("launch","guest.bin","data.bin","tokenizer.json")
    shutil.copyfile(source/"tokenizer.json",out/"tokenizer.json")
    check(sources(source)==origin,"source changed during compilation")
    files={name:digest(out/name) for name in artifacts}
    check(files["tokenizer.json"]==origin["tokenizer.json"],"tokenizer copy")
    manifest=dict(version=2 if portable else 1,capacity=capacity,vocab=vocab,source=origin,files=files,
                  link_args=args,program=digest(out/"program.inc"),calls=len(graph.calls),cache=len(pairs))
    if recurrent:
        manifest["state_kind"]=state_kind
    if ring:
        manifest["cache_rows"]=min(schedule)
        manifest["layer_rows"]=schedule
    if parallel:
        manifest["parallel_rows"]=True
    if tile>1:
        manifest["prompt_tile"]=tile
    if feedback_heads:
        manifest["feedback_heads"]=True
    if automatic:
        manifest["kv_policy"]="auto"
    if kv_tile:
        manifest["kv_tile"]=kv_tile
    if spans:
        manifest["stripes"]=spans
    if projection!="standard":
        manifest["projection"]=projection
    if attention!="standard":
        manifest["attention"]=attention
    if probe:
        manifest["decode_probe"]=True
    if batch4:
        manifest["batch_size"]=4
    if verify4:
        manifest["verify4"]=True
    if draft_screen:
        manifest["draft_screen"]=True
    if defer_head:
        manifest["defer_head"]=16384
    index=out/"guest.json"
    index.write_text(json.dumps(manifest,sort_keys=True,indent=2)+"\n")
    print("PASS typed image",out,"digest",digest(index),"files",files)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--capacity",type=int,default=512)
    cli.add_argument("--portable",action="store_true",help="Emit the typed program and layout without an ARM64 link")
    cli.add_argument("--parallel",action="store_true",help="Lower independent linear output rows to a shared CPU team")
    cli.add_argument("--cache-views",action="store_true",help="Read append-only attention state without expanding or transposing")
    cli.add_argument("--final-only",action="store_true",help="Omit terminal vocabulary scores before the last prompt row")
    cli.add_argument("--tile",type=int,choices=(1,4,8,16,32),default=1,help="Prompt positions per shared weight traversal")
    cli.add_argument("--decode-probe",action="store_true",help="Instrument one-input x86 decode and replay projections separately")
    cli.add_argument("--batch4",action="store_true",help="Compile four independent requests sharing weights")
    cli.add_argument("--verify4",action="store_true",help="Verify three history proposals and a bonus token on a causal tile")
    cli.add_argument("--draft-screen",action="store_true",help="Emit a native-only residual block proposal experiment")
    cli.add_argument("--defer-head",action="store_true",help="Share the final vocabulary read across four candidate positions")
    args=cli.parse_args()
    compile_guest(args.source,args.output,args.capacity,portable=args.portable,parallel=args.parallel,cache_views=args.cache_views,final_only=args.final_only,tile=args.tile,probe=args.decode_probe,batch4=args.batch4,verify4=args.verify4,
                  draft_screen=args.draft_screen,defer_head=args.defer_head)
