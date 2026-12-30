"""Typed sparse FFN and diagonal state operations for single-position guests."""
from ir import check


def layer(d, kind, path, args, x):
    g = d.g
    h = d.cfg["hidden_size"]
    check(x.shape == (1,1,h) and all(type(n) is int for n in args), "sequence layer arguments")
    if kind == "DiagonalState":
        check(d.recurrent and args == (h,), "diagonal state geometry")
        old = g.input("memory_"+str(len(d.state)), x.shape, "float32")
        decay = d.weight(path+".decay", (h,))
        y = g.emit("diagonal_state", [old,decay,x], x.shape, None)
        d.state.append(y)
        return y
    check(kind == "SparseSwiGLU" and len(args)==4, "sparse FFN arguments")
    width,inner,experts,k = args
    check(width==h and 1<=inner<=65536 and 1<=k<=min(8,experts) and experts<=256,
          "sparse FFN geometry")
    router = d.weight(path+".router.weight",(experts,h))
    up = d.weight(path+".gate_up",(experts,2*inner,h))
    down = d.weight(path+".down",(experts,h,inner))
    logits = g.matmul(x,router,linear=True)
    routes = g.emit("top_experts",[logits],(k,2),None)
    return expert_matrices(g,x,routes,up,down)


def expert_matrices(g,x,routes,up,down):
    k,inner = routes.shape[0],down.shape[-1]
    activation = g.emit("expert_gate",[x,routes,up],(k,inner),None)
    return g.emit("expert_sum",[activation,routes,down],x.shape,None)


def operation(op, shapes, y, formats):
    x = shapes[0]
    if op=="diagonal_state":
        check(len(y)==3 and y[:2]==(1,1) and shapes==[y,(y[2],),y]
              and formats[0]==formats[2]=="float32", "diagonal state")
        return y[-1],"o[i]=a[i]*b[i]+c[i];"
    if op in ("top_experts","top_probabilities","select_probabilities"):
        probability=op!="top_experts"
        check(x[:-1]==((1,) if probability else (1,1)) and formats==("float32",) and len(y)==2
              and y[1]==2 and 1<=y[0]<=min(x[-1],8) and x[-1]<=256,"expert routing")
        k,e = y[0],x[-1]
        weight="a[best]" if probability else "exp(a[best]-a[uint(o[0])])"
        normalize="" if op=="select_probabilities" else f"for(uint j=0;j<{k};j++)o[2*j+1]/=total;"
        # Strict comparison selects the lower ID on ties.
        return 1,(f"bool used[{e}]={{}};float total=0;"
                  f"for(uint j=0;j<{k};j++){{uint best={e};"
                  f"for(uint t=0;t<{e};t++){{if(!__builtin_isfinite(a[t])){{bad(err);return;}}"
                  f"if(!used[t]&&(best=={e}||a[t]>a[best]))best=t;}}"
                  "used[best]=true;o[2*j]=float(best);"
                  f"float w={weight};o[2*j+1]=w;total+=w;}}"
                  "if(!(total>0)){bad(err);return;}"
                  +normalize)
    check(len(shapes)==3 and formats[:2]==("float32","float32") and len(shapes[2])==3
          and len(shapes[1])==2 and shapes[1][1]==2,"expert operands")
    e,n,h = shapes[2]
    k = shapes[1][0]
    check(1<=k<=min(8,e) and e<=256,"expert count")
    # Check again before indexing, including when reading a serialized graph.
    index=(f"float id=b[2*j];if(!(id>=0.f&&id<{e}.f)||float(uint(id))!=id){{bad(err);return;}}"
           "uint expert=uint(id);")
    if op=="expert_gate":
        check(x==(1,1,h) and n%2==0 and y==(k,n//2),"gate geometry")
        return k*n//2,(f"uint j=i/{n//2};"+index+
                        f"uint p=(expert*{n}+i%{n//2})*{h};float gate=0,up=0;"
                        f"for(uint t=0;t<{h};t++){{gate+=a[t]*c[p+t];up+=a[t]*c[p+{n//2*h}+t];}}"
                        "o[i]=gate/(1.f+exp(-gate))*up;")
    check(op=="expert_sum" and x==(k,h) and y==(1,1,n),"down geometry")
    return n,(f"float sum=0;for(uint j=0;j<{k};j++){{"+index+
              f"uint p=(expert*{n}+i)*{h};float v=0;"
              f"for(uint t=0;t<{h};t++)v+=a[j*{h}+t]*c[p+t];sum+=v*b[2*j+1];}}o[i]=sum;")
