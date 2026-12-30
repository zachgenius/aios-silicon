"""Exercise state hazards independently of model fixtures."""
from copy import deepcopy
from ir import Graph,check
from memory import layout,verify
from state import transition,store
from test_memory import reject


def graph():
    g=Graph()
    token=g.input("input_ids",(1,1),"int64")
    pos=g.input("position",(1,),"int64")
    mask=g.input("mask",(1,1,1,4),"float32")
    past=[g.input(f"state_{i}",(1,2,4,8),"float32") for i in range(2)]
    row=g.emit("project",[token],(1,2,1,8),"")
    new=[g.emit("index_copy",[v,pos,row],v.shape,"") for v in past]
    g.outputs["0"]=g.emit("scores",[mask,*new],(1,1,16),"")
    g.outputs.update({"1":new[0],"2":new[1]})
    return g


def main():
    g=graph()
    pairs=transition(g,4)
    plan=layout(g,{},pairs=pairs)
    check(len(pairs)==2 and plan["state_stride"]==512,"state layout")
    _,args,out,_=g.calls[1]
    params,n,_=store(args,out)
    check(n==16 and len(params)==2 and n*4==out.count,"single-position write")
    reject(lambda:transition(g,3))
    reject(lambda:transition(g,1))
    reject(lambda:transition(g,65))
    for key in ("state_base","state_bytes","state_stride","arena_bytes"):
        bad=deepcopy(plan)
        bad[key]-=256
        reject(lambda:verify(g,bad,{},pairs))
    for k in [*pairs,*pairs.values()]:
        bad=deepcopy(plan)
        bad["slots"][k]["offset"]-=256
        reject(lambda:verify(g,bad,{},pairs))
    g.outputs["1"],g.outputs["2"]=g.outputs["2"],g.outputs["1"]
    reject(lambda:transition(g,4))
    g=graph()
    g.emit("alias",[g.inputs["state_0"].view((64,))],(64,),"")
    reject(lambda:transition(g,4))
    g=graph()
    op,args,out,_=g.calls[1]
    g.calls[1]=(op,(g.inputs["state_0"],g.inputs["input_ids"].view((1,)),args[2]),out,"")
    reject(lambda:transition(g,4))
    print("PASS single-row write, incompatible context, crossed outputs, extra alias, wrong cursor, eight corrupt layouts")


if __name__=="__main__":
    main()
