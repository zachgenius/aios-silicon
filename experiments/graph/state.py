"""Prove when a functional state transition can append directly in place."""
from collections import Counter
from ir import check


def transition(g,capacity,width=1,*,window=False,layer_rows=None):
    check(2<=capacity<=(8192 if window else 64),"context limit")
    inputs=list(g.inputs.items())
    outputs=list(g.outputs.values())
    check([name for name,_ in inputs[:3]]==["input_ids","position","mask"] and
          [(v.shape,v.dtype) for _,v in inputs[:3]]==
          [((1,width),"int64"),((width,),"int64"),((1,1,width,capacity),"float32")],"token ABI")
    check(len(inputs)>3 and len(inputs)==len(outputs)+2,"state arity")
    scores=outputs[0]
    check(len(scores.shape)==3 and scores.shape[:2]==(1,1) and scores.dtype=="float32","score ABI")
    reads=Counter(v.slot for _,args,_,_ in g.calls for v in args)
    writers={out.slot:(op,args) for op,args,out,_ in g.calls}
    if window and inputs[3][0]=="memory_0":
        check(width==1 and reads[inputs[0][1].slot]>0, "recurrent input")
        pairs={}
        for j,((name,old),new) in enumerate(zip(inputs[3:],outputs[1:],strict=True)):
            op,args=writers.get(new.slot,(None,None))
            check(name==f"memory_{j}" and op in ("diagonal_state","conv_history","selective_state")
                  and args[0]==old
                  and old.shape==new.shape and reads[old.slot]==1 and reads[new.slot]>0
                  and new.slot not in pairs and new.slot!=scores.slot and old.slot!=scores.slot,
                  "unsafe recurrent update")
            pairs[new.slot]=old.slot
        return pairs
    check(len(outputs)%2==1,"state arity")
    check(reads[inputs[2][1].slot]>0 and reads[inputs[0][1].slot]>0,"unused mask or token")
    rows=layer_rows or [capacity]*((len(inputs)-3)//2)
    check(len(rows)*2==len(inputs)-3 and max(rows)==capacity and
          all(type(n) is int and 2<=n<=capacity for n in rows),"layer cache lengths")
    pairs={}
    for j,((name,old),new) in enumerate(zip(inputs[3:],outputs[1:],strict=True)):
        op,args=writers.get(new.slot,(None,None))
        check(name==f"state_{j}" and op=="index_copy" and args[0]==old and
              args[1]==g.inputs["position"] and reads[old.slot]==1 and reads[new.slot]>0 and
              old.slot!=scores.slot and new.slot!=scores.slot and old.shape==new.shape and
              old.shape[2]==rows[j//2] and new.slot not in pairs,"unsafe cache update")
        pairs[new.slot]=old.slot
    return pairs


def store(args,out):
    # Host validates the cursor. One thread writes one element of the new row.
    _,pos,row=args
    n,w=out.shape[-2:]
    length=pos.count
    body=(f"long p=a[i/{w}%{length}];if(p<0||p>={n}){{bad(err);return;}}"
          f"o[(i/{w*length}*{n}+uint(p))*{w}+i%{w}]=b[i];")
    return (pos,row),row.count,body
