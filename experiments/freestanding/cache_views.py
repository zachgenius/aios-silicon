"""Fold single-use attention views into two prefix-limited matrix products."""
from collections import Counter

from optimize import rewrite
from ir import check


def check_circular(g, pairs):
    """Every cache pair must feed one order-independent attention reduction."""
    reads=Counter(v.slot for _,args,_,_ in g.calls for v in args)
    writers={out.slot:(op,args,out) for op,args,out,_ in g.calls}
    pos=g.inputs["position"]
    mask=g.inputs["mask"]
    prefixes=[v for op,args,v,_ in g.calls if op=="mask_prefix" and args==(mask,)]
    check(len(prefixes)<=1,"duplicate mask prefix")
    def take(v, op):
        item=writers.get(v.slot)
        check(item and item[0]==op and item[2]==v and reads[v.slot]==1,
              "unproven circular attention")
        return item[1]
    state=list(g.outputs.values())[1:]
    remaining={(k,v) for k,v in zip(state[::2],state[1::2])}
    for op,args,_,_ in g.calls:
        if op!="cache_values":
            continue
        weights,v,cursor=args
        masked,=take(weights,"softmax")
        check(g.attrs.get(weights.slot,{}).get("axis")==3,"circular softmax axis")
        scaled,bias=take(masked,"add")
        check(len(v.shape)==4 and (bias==mask or bias in prefixes) and bias.shape[-1]==v.shape[2]
              and cursor==pos, "circular mask or cursor")
        if writers.get(scaled.slot,(None,))[0]=="mul":
            scaled,factor=take(scaled,"mul")
            check(factor.shape==() and factor.slot in g.constants,"circular score scale")
        _,k,index=take(scaled,"cache_scores")
        check(index==pos and (k,v) in remaining and reads[k.slot]==reads[v.slot]==1,
              "inconsistent circular KV pair")
        remaining.remove((k,v))
    check(not remaining and reads[mask.slot]+sum(reads[v.slot]-1 for v in prefixes)==len(pairs)//2, "unproven circular attention")


def lower_cache_views(g,pairs):
    # transition() proves the cache slots, append cursor and one-token ABI.
    reads=Counter(v.slot for _,args,_,_ in g.calls for v in args)
    reads.update(v.slot for v in g.outputs.values())
    pos=g.inputs['position']
    mask=g.inputs['mask']
    masks={mask}|{v for op,args,v,_ in g.calls if op=='mask_prefix' and args==(mask,)}
    dead=set()
    edits={}
    for i,(op,_,_,_) in enumerate(g.calls):
        if op!='transpose' or i<2:
            continue
        seq=g.calls[i:i+6]
        if [x[0] for x in seq]!=['transpose','matmul','mul','add','softmax','matmul']:
            continue
        tr,qk,scale,add,soft,pv=seq
        if [len(x[1]) for x in seq]!=[1,2,2,2,1,2]:
            continue
        group=i>=4 and all(c[0]=='expand' for c in g.calls[i-2:i])
        start=i-4 if group else i-2
        a,b=g.calls[start:start+2]
        if a[0]!='index_copy' or b[0]!='index_copy':
            continue
        k,v=a[2],b[2]
        if (k.slot not in pairs or v.slot not in pairs or k.shape!=v.shape or
            len(k.shape)!=4 or k.shape[0]!=1 or a[1][1]!=pos or b[1][1]!=pos):
            continue
        _,banks,capacity,width=k.shape
        q=qk[1][0]
        if len(q.shape)!=4 or q.shape[1]%banks:
            continue
        heads=q.shape[1]
        kvshape=(1,heads,capacity,width)
        score_shape=(1,heads,1,capacity)
        if not (q.shape==(1,heads,1,width) and pv[2].shape==q.shape and
                all(c[2].shape==score_shape for c in (qk,scale,add,soft)) and
                tr[2].shape==(1,heads,width,capacity) and
                g.attrs.get(tr[2].slot,{}).get('axes')==(0,1,3,2) and
                g.attrs.get(soft[2].slot,{}).get('axis')==3 and
                qk[1][1]==tr[2] and scale[1][0]==qk[2] and scale[1][1].shape==() and
                add[1][0]==scale[2] and add[1][1] in masks and soft[1]==(add[2],) and pv[1][0]==soft[2] and
                all(x.dtype=='float32' for c in seq for x in (*c[1],c[2])) and
                all(reads[c[2].slot]==1 for c in seq[:-1])):
            continue
        if group:
            expansions=g.calls[i-2:i]
            if not all(e[1]==(x.view((1,banks,1,capacity,width)),) and
                       e[2].shape==(1,banks,heads//banks,capacity,width) and
                       reads[e[2].slot]==1 for e,x in zip(expansions,(k,v))):
                continue
            expanded_k,expanded_v=[c[2].view(kvshape) for c in expansions]
        else:
            if banks!=heads:
                continue
            expanded_k,expanded_v=k,v
        if tr[1]!=(expanded_k,) or pv[1][1]!=expanded_v:
            continue
        # Keep the scalar scale, mask and softmax exactly as captured. Unwritten
        # state is zero on the fresh request and no cursor may skip a slot.
        dead.add(tr[2].slot)
        if group:
            dead.update(c[2].slot for c in expansions)
        edits[qk[2].slot]=('cache_scores',(q,k,pos),None)
        edits[pv[2].slot]=('cache_values',(soft[2],v,pos),None)
    print('cache view pairs',len(edits)//2,'elided calls',len(dead))
    return rewrite(g,edits,dead) if edits else g


def lower_attention(g,pairs,mode):
    """Only rewrite exclusive full-cache score -> mask -> probability -> value chains."""
    check(mode in ("prefix","keys","blocked","fused"),"attention mode")
    packed=mode in ("keys","blocked","fused")
    prefix=mode in ("prefix","blocked","fused")
    check(not packed or g.inputs["mask"].shape[-1]%16==0,"key blocks require a multiple of 16 positions")
    # Reuse the pairing and single-use proof, then require the full mask,
    # exact intermediate shapes and no observable intermediate outputs.
    try:
        check_circular(g,pairs)
    except ValueError as exc:
        raise ValueError("cannot prove exclusive full attention: "+str(exc)) from exc
    mask,pos=g.inputs["mask"],g.inputs["position"]
    writers={out.slot:(op,args,out) for op,args,out,_ in g.calls}
    public={v.slot for v in g.outputs.values()}
    edits={}
    dead=set()
    for op,args,out,_ in g.calls:
        if op!="cache_values":
            continue
        weights,values,cursor=args
        masked,=writers[weights.slot][1]
        scaled,bias=writers[masked.slot][1]
        scale=()
        raw=scaled
        if writers[scaled.slot][0]=="mul":
            raw,factor=writers[scaled.slot][1]
            check(factor.dtype=="float32","attention scale")
            if prefix:
                # A non-finite factor would turn the masked zero scores into
                # NaNs, invalidating the constant -FLT_MAX tail argument.
                import numpy as np
                value=g.constants[factor.slot]
                data=getattr(value,"raw",value)
                fmt=getattr(value,"fmt","float32")
                if fmt=="bf16":
                    finite=(int(data.item())&0x7f80)!=0x7f80
                elif fmt=="fp16":
                    finite=(int(data.item())&0x7c00)!=0x7c00
                else:
                    finite=np.isfinite(data.item())
                check(finite,"non-finite attention scale")
            scale=(factor,)
            dead.add(scaled.slot)
        q,key,index=writers[raw.slot][1]
        check(key.slot in pairs and values.slot in pairs and
              key==writers[key.slot][2] and values==writers[values.slot][2] and
              key.shape==values.shape and key.shape[2]==mask.shape[-1] and
              cursor==index==pos and bias==mask and len(q.shape)==4 and
              all(x.shape==(1,q.shape[1],1,mask.shape[-1]) and x.dtype=="float32"
                  and x.slot not in public for x in (raw,scaled,masked,weights)),
              "full causal score chain")
        dead.add(masked.slot)
        if mode=="fused":
            # The single-use proof above gives this consumer exclusive access
            # to the score row. Reuse that row for exponentials until PV ends.
            dead.add(weights.slot)
            edits[out.slot]=("normalized_values",(raw,values,pos,*scale),None)
        else:
            edits[weights.slot]=("prefix_softmax",(raw,mask,pos,*scale),None)
    check(sum(op=="cache_scores" for op,_,_,_ in g.calls)==len(edits)
          and all(op not in ("prefix_softmax","normalized_values") for op,_,_,_ in g.calls),"unpaired score use")
    check(edits and sum(x.slot==mask.slot for _,a,_,_ in g.calls for x in a)==len(edits),
          "additional mask use")
    result=rewrite(g,edits,dead) if prefix else g
    keys={args[1].slot for op,args,_,_ in result.calls if op=="cache_scores"}
    for j,(op,args,out,body) in enumerate(result.calls):
        if packed and out.slot in keys:
            check(op=="index_copy","missing key append")
            result.attrs[out.slot]={"key_block":True}
        if op in ("prefix_softmax","normalized_values"):
            result.attrs[out.slot]={"proven":True}
        if op=="cache_scores":
            result.attrs[out.slot]={"live_only":prefix,"key_block":packed}
            if mode=="fused":
                # Attach the implicit causal mask to the prefix-limited
                # score producer. Both operations fit the four-input ABI.
                result.calls[j]=(op,(*args,result.inputs["mask"]),out,body)
                result.attrs[out.slot]["causal_mask"]=True
    return result
