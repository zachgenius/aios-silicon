"""Lower the same index expressions to scalar ARM64 C++ and Metal."""
import hashlib
import json
import subprocess
from pathlib import Path
from ir import check,Value,TYPES,MAX_BYTES
from tempfile import TemporaryDirectory
from memory import layout
from storage import preserve
from readers import readers,STORAGE

MATH="""
inline float gauss(float x) {
    float z=fabs(x), t=1.0f/(1.0f+0.3275911f*z);
    float e=(((((1.061405429f*t-1.453152027f)*t)+1.421413741f)*t-0.284496736f)*t+0.254829592f)*t;
    return copysign(1.0f-e*exp(-z*z),x);
}
"""


def prompt_prefix(calls,pairs):
    # A position before the last prompt token has no observable score.
    # Keep every persistent write and every possible error report. Only
    # discard a contiguous suffix, so dependencies and slot reuse are intact.
    required=[i+1 for i,(_,_,out,body) in enumerate(calls) if out.slot in pairs or "err" in body]
    check(pairs and set(pairs).issubset(out.slot for _,_,out,_ in calls),"missing prompt store")
    return max(required)


def build(g,root,source=None,*,reuse=True,context=None,opt="plain",prompt=None,component=False,window=False,archive=False,dense_tile=None,resident_replay=False,autonomous=False):
    check(g.inputs and g.outputs and g.calls,"empty program")
    check(not autonomous or (archive and context is not None and 2<=context<=16 and
          prompt is None and not component and not window and opt=="plain"),"checked replay ABI")
    check(all(isinstance(v,Value) for v in g.outputs.values()),"non-tensor result")
    from state import transition,store
    from optimize import fuse,rms_metal,projection
    check(not window or not archive or opt=="dense" and (component or prompt is not None),"window archive ABI")
    check(opt in ("plain","fuse","vector","indexed","dense"),"optimization mode")
    check(not resident_replay or (archive and opt=="plain" and not window and
          context is None and prompt is None and not component),"resident replay ABI")
    if opt!="plain":
        g=fuse(g)
    if opt in ("indexed","dense"):
        from indexed import lower
        g=lower(g,window=window)
    width=g.inputs["position"].count if component else 1
    pairs=transition(g,context,width,window=window) if context is not None else {}
    packed=preserve(g,source)
    plan=layout(g,{k:(fmt,a.nbytes) for k,(fmt,a) in packed.items()},reuse,pairs)
    size=plan["arena_bytes"]
    start=plan["constant_bytes"]
    offsets=[r["offset"] for r in plan["slots"]]
    root.mkdir(parents=True,exist_ok=False)
    (root/"memory.json").write_text(json.dumps(plan,indent=2)+"\n")
    stats={k:v for k,v in plan.items() if k!="slots"}
    print("memory",json.dumps(stats,sort_keys=True),flush=True)
    with (root/"data.bin").open("wb") as f:
        for slot,a in g.constants.items():
            f.seek(offsets[slot])
            data=packed[slot][1] if slot in packed else a
            data.tofile(f)
            check(f.tell()==offsets[slot]+plan["slots"][slot]["bytes"],"serialized span")
        f.truncate(start)
    digest=hashlib.sha256()
    with (root/"data.bin").open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            digest.update(block)
    kernels={}
    cpu=[]
    msl=["#include <metal_stdlib>\nusing namespace metal;\n",
         "inline void bad(device atomic_uint* e){atomic_store_explicit(e,1u,memory_order_relaxed);}",MATH,readers(True) if packed else ""]
    dense=[]
    if opt=="dense":
        from dense_graph import lower as dense_op
        msl[0]+="#include <metal_simdgroup_matrix>\n"
    ordered_calls=[]
    schedule=[]
    simd=set()
    for op,args,out,body in g.calls:
        count=out.count
        if out.slot in pairs:
            args,count,body=store(args,out)
        shader=body
        body=g.attrs.get(out.slot,{}).get("cpu_body",body)
        threads=count
        if op=="rms_scale":
            count=out.count//out.shape[-1]
            threads=count*32
            shader=rms_metal(out.shape[-1])
        if op=="scaled_softmax":
            from indexed import normalize
            count=out.count//out.shape[-1]
            threads=count*32
            shader=normalize(args,True)
        formats=tuple(plan["slots"][a.slot]["storage"] for a in args)
        if g.attrs.get(out.slot,{}).get("ordered_simd"):
            from source_order import ordered_projection
            check(archive and opt=="plain" and op=="linear","ordered SIMD requires checked archives")
            candidate=ordered_projection(args,out,formats)
            if candidate is not None:
                check(offsets[args[0].slot]%16==offsets[args[1].slot]%8==0,"unaligned ordered projection")
                shader=candidate
                threads=count*16
                ordered_calls.append(len(schedule))
        if (resident_replay or opt in ("vector","indexed","dense")) and op=="linear":
            candidate=projection(args,out,formats)
            if candidate is not None:
                shader=candidate
                threads=count*32
        matrix=dense_op(g,op,args,out,formats,body,dense_tile) if opt=="dense" else None
        if matrix is not None:
            shader,threads,record=matrix
            dense.append(dict(call=len(schedule),**record))
        key=(formats,out.dtype,body,shader)
        if key not in kernels:
            num=len(kernels)
            kernels[key]=num
            params=[]
            cpp=[]
            for j,v in [*enumerate(args),(4,out)]:
                fmt=plan["slots"][v.slot]["storage"]
                t,reader=STORAGE.get(fmt,(TYPES[v.dtype],None))
                name="abcdo"[j]
                var="raw"+name if reader else name
                params.append(f"device {t}* {var} [[buffer({j})]]")
                cpp.append(f"auto {var}=reinterpret_cast<{t}*>(m+h.off[{j}]);")
                if reader:
                    check(j!=4 and v.slot in packed,"invalid compact read")
                    decl=f"{reader} {name}{{{var}}};"
                    body=decl+body
                    shader=decl+shader
            params+=["device atomic_uint* err [[buffer(5)]]","uint i [[thread_position_in_grid]]"]
            msl.append(f"kernel void k{num}("+",".join(params)+"){"+shader+"}")
            cpu.append(f"case {num}:{{"+"".join(cpp)+"[&](uint i){"+body+"}(idx);break;}")
        if matrix is not None or threads!=count:
            simd.add(kernels[key])
        offsets5=[offsets[a.slot] for a in args]+[0]*(4-len(args))+[offsets[out.slot]]
        schedule.append("{%d,%d,%d,%d,{%s}}"%(kernels[key],count,len(args),threads,",".join(map(str,offsets5))))
    def io(values):
        return ",".join("{%d,%d}"%(offsets[v.slot],v.size) for v in values.values())
    def schema(values):
        return [dict(name=k,dtype=v.dtype,shape=v.shape,bytes=v.size) for k,v in values.items()]
    meta=dict(optimization=opt,simd_kernels=sorted(simd),memory=stats,inputs=schema(g.inputs),outputs=schema(g.outputs),arena_bytes=size,
              weights_sha256=digest.hexdigest(),dispatches=len(schedule),kernels=len(kernels),
              operators=sorted({call[0] for call in g.calls}))
    config=""
    if ordered_calls:
        meta["ordered_simd"]=ordered_calls
        print("ordered SIMD projections",len(ordered_calls))
    if opt=="dense":
        meta["dense"]=dense
        print("dense",len(dense),"products",sum(r["tiles"] for r in dense),"tiles",flush=True)
    if archive:
        from dense_graph import archive_kernels
        meta["archives"]=archive_kernels(root,msl,name_prefix="prefill" if component else "op",
                                         indirect=resident_replay or autonomous or (prompt is not None and not window))
        check(len(meta["archives"])==len(kernels),"archive count")
        config="#define AIOS_GRAPH_ARCHIVE 1\n"
        if autonomous:
            from dense_graph import archive_replay
            meta["controls"]=archive_replay(root)
            meta["autonomous"]=True
            config+="#define AIOS_STEP_REPLAY 1\n"
            keep=prompt_prefix(g.calls,pairs)
            if keep<len(schedule):
                meta["prompt_prefix"]=keep
                config+=f"#define AIOS_PROMPT_CALLS {keep}\n"
                print("nonfinal prompt calls",keep,"of",len(schedule),"omitted",len(schedule)-keep)
        if resident_replay:
            from dense_graph import archive_replay
            meta["optimization"]="resident replay"
            meta["controls"]=archive_replay(root)
            config+="#define AIOS_RESIDENT_REPLAY 1\n"
        msl=[]
    if pairs:
        meta["step"]=dict(capacity=context,streams=2,record="<IIq",fields=["stream","reset","token"],
                          feedback=-1,output="0",state=[dict(input_slot=old,output_slot=new)
                                                        for new,old in pairs.items()])
        config+=("#define AIOS_STEP 1\n"
                f"constexpr size_t contextLimit={context},stateBase={plan['state_base']},"
                f"stateStride={plan['state_stride']};\n")
    if prompt is not None:
        with TemporaryDirectory(dir=root) as d:
            stage=Path(d)/"stage"
            p=build(prompt,stage,source,reuse=reuse,context=context,opt=opt,component=True,window=window,
                    archive=archive,dense_tile=dense_tile)
            check(p["weights_sha256"]==meta["weights_sha256"] and p["inputs"][3:]==meta["inputs"][3:]
                  and p["outputs"]==meta["outputs"] and p["memory"]["state_stride"]==stats["state_stride"],
                  "incompatible prompt weights or state")
            # state.transition orders the links by input index in both programs.
            width=prompt.inputs["position"].count
            combined=max(size,p["arena_bytes"])
            check(combined<=MAX_BYTES and width<=context,"combined arena")
            meta["prefill"]=dict(width=width,dispatches=p["dispatches"],memory=p["memory"],
                                 shared_arena_bytes=combined)
            config=f"#define AIOS_PREFILL {width}\n"+config
            if opt=="dense":
                meta["prefill"]["dense"]=p["dense"]
            if archive:
                if not window:
                    from dense_graph import archive_replay
                    meta["controls"]=archive_replay(root)
                meta["prefill"]["archives"]=p["archives"]
                for i in range(p["kernels"]):
                    for suffix in (".metallib",".archive"):
                        file=stage/("prefill"+str(i)+suffix)
                        file.rename(root/file.name)
            (stage/"graph.inc").rename(root/"prefill.inc")
            (stage/"memory.json").rename(root/"prefill-memory.json")
    (root/"manifest.json").write_text(json.dumps(meta,indent=2)+"\n")
    code=f"""{config}constexpr size_t arena={size},weights={start};
constexpr char digest[]="{digest.hexdigest()}";
constexpr unsigned pipelines={len(kernels)};
constexpr bool needsSimd[]={{ {",".join("true" if i in simd else "false" for i in range(len(kernels)))} }};
constexpr IO inputs[]={{ {io(g.inputs)} }}, outputs[]={{ {io(g.outputs)} }};
constexpr Call calls[]={{ {",".join(schedule)} }};
const char *metalSource=R"MSL({chr(10).join(msl)})MSL";
{MATH}
{readers(False) if packed else ""}
inline void apply(const Call& h,unsigned char* m,uint idx,uint* err){{
switch(h.kernel){{{chr(10).join(cpu)}}}
}}
"""
    (root/"graph.inc").write_text(code)
    if component or window:
        return meta
    compile_host(root)
    print("native",len(schedule),"dispatches",len(kernels),"kernels",size,"bytes",digest.hexdigest(),flush=True)


def compile_host(root,*,audit=False):
    flags=["-DAIOS_AUDIT_CACHE"] if audit else []
    subprocess.run(["xcrun","clang++","-std=c++20","-O2","-ffp-contract=off","-fobjc-arc",*flags,
                    "-framework","Metal","-framework","Foundation","-iquote",str(root),
                    str(Path(__file__).with_name("run.mm")),"-o",str(root/("audit" if audit else "run"))],check=True)
