"""Lower one checked Qwen3 position into a static Metal dispatch table."""
import copy
import hashlib
import json
import math
from graph import ROOT, CONFIG, build, graph, schema as shapes, require

BUFFERS=["nil","weights","arena","cache","tape","logits","partials","chosen","ranges","capture"]
KERNELS=dict(gather="replay_embed",irRms="rms",irMat="project",irRotate="replay_rotate",
             irAttend="replay_attend",irGate="replay_gate_fixed",irSwiglu="swiglu",
             advance="advance",irSelect="select_id",recordID="record_id")
PIPES=list(KERNELS)


def allocate(g):
    # Closed intervals include the dispatch reading the old value. Reuse a
    # whole slot only if no live interval of either resource overlaps.
    sizes=g["scratch_bytes"]
    spans={k:[] for k in sizes}
    for op in g["operations"]:
        t=op["id"]
        for k in op["reads"]:
            if k in spans:
                spans[k][-1][1]=t
        for k in op["writes"]:
            if k in spans and k not in op["reads"]:
                spans[k].append([t,t])
    def conflict(a,b):
        return any(i<=l and k<=j for i,j in spans[a] for k,l in spans[b])
    offsets={}
    for name in sorted(sizes,key=lambda n:(-sizes[n],n)):
        off=0
        for other,start in sorted(offsets.items(),key=lambda item:item[1]):
            if not conflict(name,other):
                continue
            if off+sizes[name]<=start:
                break
            off=max(off,start+sizes[other])
        offsets[name]=off
    for a in offsets:
        for b in offsets:
            if a!=b and conflict(a,b):
                require(offsets[a]+sizes[a]<=offsets[b] or offsets[b]+sizes[b]<=offsets[a],"live overlap")
    return dict(offsets=offsets,intervals=spans,bytes=max(offsets[k]+sizes[k] for k in offsets))


def lower(g,split=False):
    tensors=g["tensors"]
    c=g["spec"]
    require(g==graph(c,tensors,(g["source"],g["config"])),"graph contract")
    schema=shapes(c)
    end=0
    for key,item in sorted(tensors.items(),key=lambda e:e[1]["offset"]):
        dims=schema[key]
        require(item==dict(shape=dims,bytes=2*math.prod(dims),offset=end,bits=16),"tensor span "+key)
        end+=item["bytes"]
    require(end==(1192099840 if c==CONFIG else 16381470720) and tensors["model.embed_tokens.weight"]["offset"]==0,"image")
    memory=allocate(g)
    cmds=[]
    v=g["vocab"]
    tile=1024
    tiles=(v+tile-1)//tile
    profile=dict(width=c["hidden_size"],ff=c["intermediate_size"],
                 heads=c["num_attention_heads"],kvHeads=c["num_key_value_heads"],
                 headDim=c["head_dim"],tile=tile)
    def emit(pipe,groups,threads,bindings,a=0,b=0):
        def bind(k):
            if k in tensors:
                return ["weights",tensors[k]["offset"]]
            if k in memory["offsets"]:
                return ["arena",memory["offsets"][k]]
            require(k in BUFFERS,"buffer")
            return [k,0]
        require(pipe in PIPES and 0<groups<=v and threads in (32,128) and len(bindings)<=5,"dispatch")
        cmds.append(dict(pipe=pipe,groups=groups,threads=threads,
                         args=[bind(k) for k in bindings],constants=[a,b]))
    # A graph operation may emit several commands. Record dispatch offsets
    # here, never use graph ordinals as command buffer indices.
    bounds={}
    for node in g["operations"]:
        op=node["op"]
        w=node["weights"]
        r=node["reads"]
        layer=node["layer"]
        if op in ("advance","head","commit"):
            require(op not in bounds,"duplicate replay marker")
            bounds[op]=len(cmds)
        if op=="embedding":
            emit("gather",c["hidden_size"]//512,128,[w[0],"x","tape"])
        elif op=="norm":
            emit("irRms",1,32,[r[0],w[0],"tmp"])
        elif op in ("qkv","gate_up","residual","head"):
            dims=[tensors[k]["shape"] for k in w]
            rows=sum(d[0] for d in dims)
            cols=dims[0][1]
            require(all(d[1]==cols for d in dims),"incompatible fusion")
            for x,y in zip(w,w[1:]):
                require(tensors[x]["offset"]+tensors[x]["bytes"]==tensors[y]["offset"],"fusion gap")
            args=[w[0],r[0],node["writes"][0]]
            if op=="gate_up":
                emit("irGate",rows//4,128,args)
            else:
                emit("irMat",rows//4,128,args,cols//4,int(op=="residual"))
            # Diagnostic lowering: two non-overlapping row ranges, identical
            # reductions, different lengths for both prefix and decode tail.
            if split and (op=="head" or (op=="gate_up" and layer==0)):
                require(rows%8==0 and cmds[-1]["groups"]==rows//4,"split geometry")
                cmds[-1]["groups"]=rows//8
                second=copy.deepcopy(cmds[-1])
                second["args"][0][1]+=rows//2*cols*2
                second["args"][2][1]+=rows//2*4
                cmds.append(second)
            if op=="head":
                bounds["score"]=len(cmds)
        elif op=="rotate_store":
            emit("irRotate",c["num_attention_heads"]+c["num_key_value_heads"],32,["qkv",*w,"cache","tape"],1,layer)
        elif op=="attention":
            emit("irAttend",c["num_attention_heads"],32,["qkv","cache","att","nil","tape"],1,layer)
        elif op=="swiglu":
            emit("irSwiglu",c['intermediate_size']//128,128,["ff"])
        elif op=="advance":
            emit("advance",1,32,["tape"])
        elif op=="top_tiles":
            emit("irSelect",tiles,32,["logits","chosen","partials"],v)
        elif op=="top_id":
            emit("irSelect",1,32,["logits","partials","chosen"],tiles,1)
        elif op=="commit":
            emit("recordID",1,128,["tape","chosen","ranges","logits","capture"],len(cmds)+1)
        else:
            raise ValueError(op)
        if op=="advance":
            bounds["prefix"]=len(cmds)
    return dict(commands=cmds,memory=memory,cache=g["cache"],prefix=bounds["prefix"],
                head=bounds["head"],score=bounds["score"],commit=bounds["commit"],
                limits=g["limits"],vocab=v,tiles=tiles,split=split,profile=profile)


def validate(plan):
    commands=plan["commands"]
    prefix,head,score,commit=(plan[k] for k in ("prefix","head","score","commit"))
    require(0<prefix<head<score<commit==len(commands)-1,"command boundaries")
    require(commands[prefix-1]["pipe"]=="advance" and
            commands[commit]["pipe"]=="recordID" and
            commands[commit]["constants"]==[len(commands),0],"continuation range")
    pos=0
    first=commands[head]
    for cmd in commands[head:score]:
        require(cmd["pipe"]=="irMat" and cmd["threads"]==128 and cmd["groups"]>0 and
                cmd["constants"]==first["constants"] and cmd["constants"][1]==0 and
                cmd["args"][0]==["weights",first["args"][0][1]+pos*cmd["constants"][0]*8] and
                cmd["args"][1]==first["args"][1] and cmd["args"][2]==["logits",pos*4],
                "head row coverage")
        pos+=cmd["groups"]*4
    require(pos==plan["vocab"] and commands[score]["groups"]==plan["tiles"] and
            commands[score]["pipe"]=="irSelect","incomplete head")
    p=plan["profile"]
    shape=plan["cache"]["shape"]
    require(p["headDim"]==128 and p["kvHeads"]>0 and p["heads"]%p["kvHeads"]==0 and
            shape[2:]==[2,p["kvHeads"]*p["headDim"]] and
            p["width"]==4*first["constants"][0] and p["width"]%512==0 and
            p["tile"]>0 and (pos+p["tile"]-1)//p["tile"]==plan["tiles"],"kernel geometry")
    for cmd in commands:
        if cmd["pipe"]=="irGate":
            require(cmd["groups"]*4<=p["ff"]*2,"gate geometry")
        if cmd["pipe"]=="irSwiglu":
            require(cmd["groups"]*cmd["threads"]==p["ff"],"MLP geometry")
        if cmd["pipe"]=="irAttend":
            require(cmd["groups"]==p["heads"],"head geometry")
    limits=plan["limits"]
    require(0<limits["outputs"]<=64 and limits["positions"]==128 and
            plan["cache"]["shape"][1]==limits["positions"] and
            plan["cache"]["bytes"]==math.prod(plan["cache"]["shape"])*4,"replay capacity")


def header(plan):
    validate(plan)
    rows=[]
    for cmd in plan["commands"]:
        bindings=cmd["args"]+[["nil",0]]*(5-len(cmd["args"]))
        args=",".join("{%d,%d}"%(BUFFERS.index(k),off) for k,off in bindings)
        rows.append("{%d,%d,%d,%d,%d,{%s}},"%(PIPES.index(cmd["pipe"]),cmd["groups"],
                     cmd["threads"],*cmd["constants"],args))
    fields=dict(layers=plan["cache"]["shape"][0],arenaBytes=plan["memory"]["bytes"],cacheBytes=plan["cache"]["bytes"],
                prefix=plan["prefix"],headBegin=plan["head"],scoreCount=plan["score"],
                commitIndex=plan["commit"],positions=plan["limits"]["positions"],
                outputs=plan["limits"]["outputs"],vocab=plan["vocab"],tiles=plan["tiles"])
    for name in ("width","ff","heads","kvHeads","headDim","tile"):
        fields[name]=plan["profile"][name]
    dims=",".join(f"{k}={v}" for k,v in fields.items())
    names=",".join(json.dumps(KERNELS[p]) for p in PIPES)
    slots=",".join("buf"+k.title() for k in BUFFERS+["program","state"])
    return """#pragma once
namespace aot {
struct Arg {unsigned buffer; size_t offset;};
struct Cmd {unsigned pipe,groups,threads,a,b; Arg args[5];};
inline constexpr unsigned %s;
inline constexpr const char* kernels[]={%s};
enum BufferSlot : unsigned {%s,bufferCount};
inline constexpr Cmd program[]={
%s
};
}
"""%(dims,names,slots,"\n".join(rows))


def main():
    g=build()
    plan=lower(g)
    (ROOT/"plan.json").write_text(json.dumps(plan,sort_keys=True,indent=2)+"\n")
    text=header(plan)
    (ROOT/"schedule.hpp").write_text(text)
    print("E77 scratch bytes",sum(g["scratch_bytes"].values()),"to",plan["memory"]["bytes"],
          "KV",plan["cache"]["bytes"],"offsets",plan["memory"]["offsets"])
    print("schedule",hashlib.sha256(text.encode()).hexdigest())
    require(plan==lower(json.loads((ROOT/"graph.json").read_text())),"round trip")
    for key in ("edge","shape","offset","prefix","order","cache"):
        bad=copy.deepcopy(g)
        w=bad["tensors"]["model.layers.2.self_attn.k_proj.weight"]
        if key=="edge": bad["operations"][3]["depends"]=[]
        if key=="shape": w["shape"][0]+=1
        if key=="offset": w["offset"]+=256
        if key=="prefix": bad["prefix"]-=1
        if key=="order": bad["operations"].reverse()
        if key=="cache": bad["cache"]["bytes"]-=1
        try:
            lower(bad)
        except ValueError:
            continue
        raise AssertionError(key)
    print("PASS graph round trip and six rejected mutations")


if __name__=="__main__":
    main()
