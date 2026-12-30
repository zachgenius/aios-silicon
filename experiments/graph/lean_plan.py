"""Certify single-bank feedback by matching state uses to their sole update."""
def plan(events,bank):
    writes={}
    saves={}
    sizes={}
    for i,(reads,outputs) in enumerate(events):
        for off,size in (*reads,*outputs):
            if off<0 or size<=0 or (off|size)%256 or off+size>bank or sizes.setdefault(off,size)!=size:
                raise ValueError("state extent")
        if any(off in writes for off,size in reads):
            raise ValueError("old state read after overwrite")
        for off,size in outputs:
            if off in writes:
                raise ValueError("duplicate state write")
            writes[off]=i
            if (off,size) in reads:
                if i in saves:
                    raise ValueError("multiple simultaneous saves")
                saves[i]=(off,size)
    end=0
    for off,size in sorted(sizes.items()):
        if off!=end or off not in writes:
            raise ValueError("incomplete or overlapping state")
        end+=size
    if end!=bank or not saves:
        raise ValueError("missing state")
    return saves,max(size for off,size in saves.values())


def reuse_column(source,shape,threads,old,new):
    # One SIMD group owns one (head, column). Each lane reads its own
    # disjoint k indices into registers before storing exactly those indices.
    b,h,k,d=shape
    address=f"[(head*{k}+j)*{d}+col]"
    load=f"p{old}"+address
    write=f"p{new}"+address
    loop=f"for(uint j=lane;j<{k};j+=32)"
    if not (b==1 and k%32==0 and threads==32*h*d and
            f"uint cell=i/32,lane=i%32,head=cell/{d},col=cell%{d};" in source and
            source.count(f"p{old}[")==source.count(f"p{new}[")==1 and
            loop+"state[j/32]="+load+";" in source and (loop+write+"=state[j/32];").replace(" ","") in "".join(source.split()) and
            source.index(load)<source.index(write)):
        raise ValueError("unsupported column access")
    return source.replace(load,write)


def reuse_counter(source,n):
    expr="o[i]=long((unsigned long)a[i]+1u);"
    if n!=1 or source.count(expr)!=1 or source.count("a[")!=1 or source.count("o[")!=1:
        raise ValueError("unsupported counter access")
    return source.replace(expr,expr.replace("a[i]","o[i]"))
