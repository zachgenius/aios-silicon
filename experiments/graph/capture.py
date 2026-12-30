"""Offline capture of a local safetensors directory or a GGUF file."""
import operator
import torch
from routing import lower_tensor,lower_tuple
import transformers as hf
from torch.fx.node import map_arg
from ir import broadcast,Graph,Value,check,coord,offset,shape_of,spatial


def load(path,task):
    gguf=path.suffix.lower()==".gguf"
    root=path.parent if gguf else path
    opts=dict(local_files_only=True,trust_remote_code=False)
    if gguf:
        opts["gguf_file"]=path.name
    else:
        check((path/"config.json").is_file() and any(path.glob("*.safetensors")),
              "expected config.json and safetensors, or one supported GGUF")
    cfg=hf.AutoConfig.from_pretrained(str(root),**opts)
    if gguf and getattr(cfg,"pad_token_id",None)==0xffffffff:
        cfg.pad_token_id=None
    if hasattr(cfg,"use_cache"):
        cfg.use_cache=False
    if task=="auto" and cfg.architectures:
        name,=cfg.architectures
        check(name.isidentifier() and not name.startswith("_"),"invalid architecture")
        cls=getattr(hf,name,None)
        check(isinstance(cls,type) and issubclass(cls,hf.PreTrainedModel) and
              cls.config_class==type(cfg),"unsupported installed architecture "+name)
        opts.pop("trust_remote_code")
    else:
        cls={"auto":hf.AutoModel,"base":hf.AutoModel,"causal-lm":hf.AutoModelForCausalLM,
             "image-classification":hf.AutoModelForImageClassification,
             "classification":hf.AutoModelForSequenceClassification}[task]
    if not gguf:
        opts["use_safetensors"]=True
    model,info=cls.from_pretrained(str(root),config=cfg,torch_dtype=torch.float32,
                                   attn_implementation="eager",output_loading_info=True,**opts)
    check(not (info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]),
          "incomplete checkpoint "+str(info)[:400])
    print("offline source",type(model).__name__,"unused tensors",len(info["unexpected_keys"]),flush=True)
    return model.cpu().eval()


def lower_op(g,op,args,kw,shape,dtype):
    a=args[0]
    if op in ("view","_unsafe_view","reshape","unsqueeze","squeeze","clone","contiguous","detach","alias"):
        return a.view(shape)
    if op in ("permute","transpose"):
        axes=list(range(len(a.shape)))
        if op=="transpose":
            x,y=args[1:]
            axes[x],axes[y]=axes[y],axes[x]
        else:
            axes=[x%len(axes) for x in args[1]]
        return g.permute(a,axes)
    if op=="expand":
        return g.expand(a,shape)
    if op in ("slice","select"):
        axis=(args[1] if len(args)>1 else 0)%len(a.shape)
        if op=="slice":
            start,_,step=slice(*([*args[2:],None,None,None][:3])).indices(a.shape[axis])
            if shape==a.shape and start==0 and step==1:
                return a
            coords=[coord(shape,j) for j in range(len(shape))]
            coords[axis]=f"{start}+{coords[axis]}*{step}"
        else:
            coords=[coord(shape,j) for j in range(len(shape))]
            coords.insert(axis,str(args[2]%a.shape[axis]))
        attrs=dict(axis=axis,start=start,step=step) if op=="slice" else {}
        return g.emit(op,[a],shape,f"o[i]=a[{offset(a.shape,coords)}];",dtype,**attrs)
    if op=="_to_copy":
        check(a.dtype=="int64" and dtype=="float32" and kw=={"dtype":torch.float32},"cast")
        return g.emit(op,[a],shape,"o[i]=float(a[i]);")
    if op=="index_copy":
        _,axis,pos,row=args
        check(len(shape)==4 and axis in (-2,2) and shape==a.shape and
              row.shape==(*shape[:2],pos.count,shape[3]) and pos.shape==(pos.count,) and
              1<=pos.count<=shape[2] and
              a.dtype==row.dtype==dtype=="float32" and pos.dtype=="int64","index_copy layout")
        n,w=shape[-2:]
        length=pos.count
        code=(f"o[i]=a[i];for(uint j=0;j<{length};++j){{long p=b[j];"
              f"if(p<0||p>={n}){{bad(err);return;}}"
              f"if(i/{w}%{n}==uint(p))o[i]=c[(i/{n*w}*{length}+j)*{w}+i%{w}];}}")
        return g.emit(op,[a,pos,row],shape,code)
    if op=="cat":
        axis=(args[1] if len(args)>1 else 0)%len(shape)
        code=""
        start=0
        for v,p in zip(a,"abcd",strict=False):
            coords=[coord(shape,j) for j in range(len(shape))]
            j=coords[axis]
            coords[axis]=f"{j}-{start}"
            start+=v.shape[axis]
            code+=f"if({j}<{start}){{o[i]={p}[{offset(v.shape,coords)}];return;}}"
        return g.emit(op,a,shape,code,dtype,axis=axis)
    if op in ("pad","hardtanh","max_pool2d","adaptive_avg_pool2d"):
        from spatial_ops import window
        return window(g,op,args,kw)
    if op=="conv2d":
        check(not kw,"unsupported convolution attributes")
        _,w,b,stride,pad,dilation,groups=(*args,*[None,[1,1],[0,0],[1,1],1][len(args)-2:])
        check(isinstance(pad,(tuple,list)),"explicit convolution padding required")
        return spatial(g,"Conv",[a,w]+([b] if b is not None else []),
                       dict(strides=stride,pads=[*pad,*pad],dilations=list(dilation),group=groups))
    if op=="embedding":
        return g.gather(a,args[1])
    if op in ("linear","matmul","mm","bmm"):
        return g.matmul(*args,linear=op=="linear")
    if op=="mean":
        axis,=args[1]
        return g.reduce(op,a,axis,len(args)>2 and args[2])
    if op=="softmax":
        return g.reduce(op,a,args[1])
    if op=="layer_norm":
        check(len(args[1])==1 and len(args)>=4 and all(x is not None for x in args[2:4]),"layer norm")
        n=args[1][0]
        eps=args[4] if len(args)>4 else 1e-5
        check(0<float(eps)<1,"layer norm epsilon")
        code=f"""uint base=i/{n}*{n};float mu=0,v=0;
        for(uint j=0;j<{n};++j)mu+=a[base+j];
        mu/={n}.0f;
        for(uint j=0;j<{n};++j){{float d=a[base+j]-mu;v+=d*d;}}
        o[i]=(a[i]-mu)/sqrt(v/{n}.0f+{float(eps):.10e}f)*b[i%{n}]+c[i%{n}];"""
        return g.emit(op,[a,*args[2:4]],shape,code,epsilon=float(eps))
    if op in ("add","le") and len(args)==2 and all(isinstance(x,Value) and x.dtype=="int64" for x in args):
        check(not kw and dtype==("int64" if op=="add" else "bool"),"integer point attributes")
        x,y=(p+"["+broadcast(v.shape,shape)+"]" for p,v in zip("ab",args))
        expr = f"long((unsigned long){x}+(unsigned long){y})" if op=="add" else f"{x}<={y}"
        return g.emit(op,args,shape,"o[i]="+expr+";",dtype)
    if op=="eq" and a.dtype=="int64":
        check(len(args)==2 and not kw and dtype=="bool" and type(args[1]) is int,
              "expected int64 scalar comparison")
        other=g.constant(torch.tensor(args[1],dtype=torch.int64).numpy())
        return g.emit(op,[a,other],a.shape,"o[i]=a[i]==b[0];","bool")
    if op=="masked_fill":
        _,mask,fill=args
        check(not kw and a.dtype==dtype=="float32" and mask.dtype=="bool"
              and (not isinstance(fill,Value) or fill.shape==()),"masked fill attributes")
        return lower_op(g,"where",(mask,fill,a),{},shape,dtype)
    if op=="where":
        check(len(args)==3 and not kw and a.dtype=="bool" and dtype=="float32","where attributes")
        def branch(x):
            if isinstance(x,Value):
                check(x.dtype==dtype,"where type")
                return x
            check(type(x) in (float,int),"where scalar")
            return g.constant(torch.tensor(x,dtype=torch.float32).numpy())
        vs = [a,branch(args[1]),branch(args[2])]
        x,y,z = (p+"["+broadcast(v.shape,shape)+"]" for p,v in zip("abc",vs))
        return g.emit(op,vs,shape,f"o[i]={x}?{y}:{z};")
    if op=="add" and dtype=="int64" and a.dtype=="int64" and a.shape==() and len(args)==2:
        check(type(args[1]) is int and args[1]==1 and not kw,"scalar increment")
        return g.emit("increment",[a],(),"o[i]=long((unsigned long)a[i]+1u);",dtype)
    if op in ("add","sub","mul","div","pow","rsub"):
        check(len(args)==2 and kw.get("alpha",1)==1 and not kw.get("rounding_mode"),"binary attributes")
        def val(x):
            return x if isinstance(x,Value) else g.constant(torch.tensor(x,dtype=torch.float32).numpy())
        x,y=args
        if op=="pow" and y==2:
            return g.point("mul",x,x)
        check(op!="pow","only square supported")
        if op=="rsub":
            return g.point("sub",val(y),val(x))
        return g.point(op,val(x),val(y))
    if op in ("rsqrt","silu","relu","sqrt","gelu","tanh","neg","sigmoid","sin","cos","exp"):
        check(op!="gelu" or kw.get("approximate","none")=="none","GELU mode")
        return g.point(op,a)
    return lower_tensor(g,op,args,kw,shape,dtype)


def capture(model,inputs):
    ep=torch.export.export(model,(),kwargs=inputs,strict=False).run_decompositions({})
    return lower_export(ep,inputs)


def lower_export(ep,inputs,*,mutations=(),checked_math=False,labels=None,position_capacity=None):
    """Only explicitly audited user mutations may leave as extra graph outputs."""
    g=Graph(checked_math=checked_math)
    seen=set()
    env={}
    by_storage={}
    def value(t):
        if not isinstance(t,torch.Tensor):
            return t
        k=(t.data_ptr(),tuple(t.shape),tuple(t.stride()),t.dtype)
        if k not in by_storage:
            by_storage[k]=g.constant(t.detach().numpy())
        return by_storage[k]

    tables,dead={},set()
    if position_capacity is not None:
        from position_tables import prepare
        check(inputs["position"].shape==(1,) and inputs["position"].dtype==torch.int64,"position ABI")
        tables,dead=prepare(ep,position_capacity)
    specs=iter(ep.graph_signature.input_specs)
    for node in ep.graph.nodes:
        if node in dead:
            continue
        if node in tables:
            table=g.constant(tables[node])
            out=g.gather(table,g.inputs["position"]).view(node.meta["val"].shape)
            env[node]=out
            if labels is not None:
                labels[out.slot]=node.name
            continue
        if node.op=="placeholder":
            spec=next(specs)
            kind=spec.kind.name
            if kind=="USER_INPUT":
                data=inputs[spec.arg.name]
                env[node]=g.input(spec.arg.name,data.shape,str(data.numpy().dtype))
            elif kind in ("PARAMETER","BUFFER","CONSTANT_TENSOR"):
                env[node]=(ep.state_dict if spec.target in ep.state_dict else ep.constants)[spec.target]
            else:
                raise ValueError("unsupported input "+kind)
            continue
        if node.op=="output":
            for j,out in enumerate(node.args[0]):
                spec=ep.graph_signature.output_specs[j]
                if spec.kind.name=="USER_INPUT_MUTATION":
                    check(spec.target in mutations and spec.target not in seen,"unexpected state mutation")
                    seen.add(spec.target)
                else:
                    check(spec.kind.name=="USER_OUTPUT","mutable output")
                g.outputs[str(j)]=value(env[out])
            break
        if node.op=="call_function" and node.target is operator.getitem:
            seq,index=node.args
            check(type(index) is int and isinstance(env[seq],(tuple,list)) and
                  -len(env[seq])<=index<len(env[seq]),"static tuple index")
            env[node]=env[seq][index]
            continue
        check(node.op=="call_function" and isinstance(node.target,torch._ops.OpOverload),
              "unsupported node "+str(node.target))
        op=str(node.target).split(".")[1]
        if op=="_assert_tensor_metadata":
            continue
        check(node.target.namespace=="aten" and not node.target._schema.is_mutable and
              torch.Tag.nondeterministic_seeded not in node.target.tags,"non-functional node")
        args,kw=map_arg((node.args,node.kwargs),lambda n:env[n])
        if not any(isinstance(env[n],Value) for n in node.all_input_nodes):
            env[node]=node.target(*args,**kw)
            continue
        args,kw=map_arg((node.args,node.kwargs),lambda n:value(env[n]))
        meta=node.meta["val"]
        if isinstance(meta,(tuple,list)):
            if op=="_native_batch_norm_legit_no_training":
                from spatial_ops import batch_norm
                check(len(meta)==3 and all(u.target is operator.getitem and u.args[1]==0
                                           for u in node.users),"batch norm statistics consumed")
                outputs=(batch_norm(g,args,kw),)
                meta=meta[:1]
            else:
                outputs=lower_tuple(g,op,args,kw)
            check(len(outputs)==len(meta) and all(v.shape==tuple(m.shape) and v.dtype==str(m.dtype).split(".")[-1]
                  for v,m in zip(outputs,meta)),"tuple shape or dtype")
            env[node]=outputs
            continue
        check(isinstance(meta,torch.Tensor),"unsupported result "+str(node.target))
        shape=shape_of(meta.shape)
        dtype=str(meta.dtype).split(".")[-1]
        try:
            out=lower_op(g,op,args,kw,shape,dtype)
            check((out.shape,out.dtype)==(shape,dtype),"output type or extent drift")
        except Exception as e:
            raise ValueError(f"{node.name} {node.target}: {e}") from e
        env[node]=out
        if labels is not None:
            labels.setdefault(out.slot,node.name)
    check(seen==set(mutations),"missing state mutation")
    print("captured",len(list(ep.graph.nodes)),"nodes",len(g.calls),"dispatches",flush=True)
    return g
