"""Single-position selective scan with a causal depthwise convolution."""
import ast
from hashlib import sha256

from ir import check


def mixer(methods, functions):
    """Pin just the reviewed intrinsic and helper bodies, never import model code."""
    forward=methods.get("forward")
    if not forward or not any(isinstance(x,ast.Call) and isinstance(x.func,ast.Name)
                              and x.func.id=="mamba_scan_forward" for x in ast.walk(forward)):
        return False
    names=("causal_conv1d_forward","causal_conv1d_update","causal_conv1d_fn",
           "mamba_scan_forward","mamba_selective_scan","mamba_selective_state_update",
           "apply_mask_to_padding_states")
    nodes=[methods["__init__"],forward,*(functions[k] for k in names)]
    body="\n".join(ast.unparse(node) for node in nodes)
    check(sha256(body.encode()).hexdigest()=="5690631e93e1697c33a7b3a01efebe16b8e61bacd774a66128d894a613c91eed","unreviewed selective scan definition")
    return True


def configure(c):
    h,w,r,s,k=(c[key] for key in ("hidden_size","intermediate_size","time_step_rank",
                                  "state_size","conv_kernel"))
    check(all(type(x) is int and 1<=x<=65536 for x in (h,w,r,s,k))
          and k<=32 and s<=256 and h%16==w%16==r%16==0 and
          c["hidden_act"]=="silu" and c["use_bias"] is False and c["use_conv_bias"] is True
          and c["residual_in_fp32"] is True and c.get("rms_norm",True) is True and
          not any(c.get(key) for key in ("ssm_cfg","use_mambapy","use_associative_scan")),
          "selective state geometry or options")
    c.setdefault("max_position_embeddings",2048)
    c.setdefault("layer_types",["recurrent"]*c["num_hidden_layers"])
    check(c["layer_types"]==["recurrent"]*c["num_hidden_layers"],"selective layer schedule")
    c.setdefault("tie_word_embeddings",True)
    c.setdefault("return_dict",True)
    c.setdefault("output_hidden_states",False)


def lower(d,path,x):
    g,c=d.g,d.cfg
    h,w,r,s,k=(c[key] for key in ("hidden_size","intermediate_size","time_step_rank",
                                  "state_size","conv_kernel"))
    check(x.shape==(1,1,h),"selective input")
    def weight(key,*shape):
        return d.weight(path+"."+key,shape)
    def project(arg,name,n,bias=False):
        return d.layer("Linear",path+"."+name,(arg.shape[-1],n),dict(bias=bias),arg)
    def part(arg,start,n):
        return g.emit("split",[arg],(1,1,n),None,axis=2,start=start)
    def update(op,n,*args):
        old=g.input("memory_"+str(len(d.state)),(1,w,n),"float32")
        new=g.emit(op,[old,*args],old.shape,None)
        d.state.append(new)
        return new
    projected=project(x,"in_proj",2*w)
    u,z=part(projected,0,w),part(projected,w,w)
    history=update("conv_history",k,u)
    u=g.emit("depthwise_silu",[history,weight("conv1d.weight",w,1,k),
                              weight("conv1d.bias",w)],u.shape,None)
    coeff=project(u,"x_proj",r+2*s)
    dt=project(part(coeff,0,r),"dt_proj",w,True)
    dt=g.emit("softplus",[dt],dt.shape,None)
    b,c_out=part(coeff,r,s),part(coeff,r+s,s)
    delta=g.point("mul",dt.view((1,w,1)),b)
    drive=g.point("mul",delta,u.view((1,w,1)))
    state=update("selective_state",s,weight("A_log",w,s),dt,drive)
    y=g.emit("state_readout",[state,c_out,u,weight("D",w)],u.shape,None)
    return project(g.emit("silu_mul",[z,y],y.shape,None),"out_proj",h)


def operation(op,shapes,y,formats):
    check(all(fmt=="float32" for fmt in formats),"selective scan requires FP32")
    if op=="softplus":
        check(len(y)==3 and y[:2]==(1,1) and shapes==[y],"softplus geometry")
        # log(1+t) = 2 atanh(t/(2+t)), 0 <= t <= 1. The series ratio is <= 1/9.
        return y[-1],("float v=a[i];double t=exp(v>0?-v:v),u=t/(2+t),term=u,sum=u;"
                      "for(uint j=3;j<=19;j+=2){term*=u*u;sum+=term/j;}"
                      "o[i]=float(2*sum)+(v>0?v:0.f);")
    check(shapes and len(shapes[0])==3,"selective state rank")
    batch,w,n=shapes[0]
    check(batch==1 and w>=1 and 1<=n<=256,"state shape")
    row=(1,1,w)
    if op=="conv_history":
        check(n<=32 and y==shapes[0] and shapes==[y,row],"history geometry")
        return w,(f"uint p=i*{n};for(uint j=1;j<{n};j++)o[p+j-1]=a[p+j];o[p+{n-1}]=b[i];")
    if op=="depthwise_silu":
        check(y==row and shapes==[(1,w,n),(w,1,n),(w,)],"convolution geometry")
        return w,(f"float v=c[i];for(uint j=i*{n};j<(i+1)*{n};j++)v+=a[j]*b[j];"
                  "o[i]=v/(1.f+exp(-v));")
    if op=="selective_state":
        check(shapes==[y,(w,n),row,y],"selective state geometry")
        return w*n,f"o[i]=exp(-exp(b[i])*c[i/{n}])*a[i]+d[i];"
    check(op=="state_readout" and y==row and shapes==[(1,w,n),(1,1,n),row,(w,)],"state readout")
    return w,(f"float v=0;for(uint j=0;j<{n};j++)v+=a[i*{n}+j]*b[j];o[i]=v+c[i]*d[i];")
