"""Negative coverage of the long schedule recognizer on unrelated head geometry."""
import numpy as np
from ir import Graph,check
from window_plan import pattern
from test_memory import reject


def fixture():
    g=Graph()
    ids=g.input("input_ids",(1,1),"int64")
    pos=g.input("position",(1,),"int64")
    mask=g.input("mask",(1,1,1,64),"float32")
    states=[g.input(f"state_{i}",(1,2,64,32),"float32") for i in range(2)]
    row=g.emit("fixture",[ids],(1,2,1,32),"")
    q=g.emit("fixture",[ids],(1,6,1,32),"")
    kv=[g.emit("index_copy",[s,pos,row],s.shape,"") for s in states]
    k,v=[g.expand(x.view((1,2,1,64,32)),(1,2,3,64,32)).view((1,6,64,32)) for x in kv]
    kt=g.permute(k,[0,1,3,2])
    scores=g.matmul(q,kt)
    scaled=g.point("mul",scores,g.constant(np.array(.1,dtype=np.float32)))
    weights=g.reduce("softmax",g.point("add",scaled,mask),-1)
    y=g.matmul(weights,v)
    g.outputs.update(scores=y.view((1,1,192)),key=kv[0],value=kv[1])
    return g,kt,weights,scores


if __name__=="__main__":
    for j in range(5):
        g,kt,w,s=fixture()
        check(pattern(g,1)==(6,2,32),"geometry")
        if j==0:
            g.attrs[kt.slot]["axes"]=(0,2,1,3)
        elif j==1:
            g.attrs[w.slot]["axis"]=2
        else:
            v=[s,g.outputs["key"],g.inputs["mask"]][j-2]
            g.emit("another_reader",[v],v.shape,"")
        reject(lambda:pattern(g,1))
    print("PASS alternate geometry, rejected wrong transpose, axis, shared scores, cache and mask")
