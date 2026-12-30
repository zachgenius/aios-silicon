"""E345. Color intermediate cache lifetimes into the idle feedback bank."""
from ir import check
from memory import padded,place


def compact_layout(g,calls,state,stride,width):
    # The tile always begins on an even position. The scalar worker consumes
    # bank zero next, then replaces every field of bank one.
    fields = {off:g.values[slot].size for slot,off in state.items() if off<stride}
    spans = {(field,0):(-1,-1) for field in fields}
    for j,(i,t) in enumerate(calls):
        _,args,y,_ = g.calls[i]
        for row in (range(width) if t is None else (t,)):
            for x in args:
                if x.slot not in state:
                    continue
                n,field = divmod(state[x.slot],stride)
                key = field,n+row
                check(key in spans and spans[key][0]<j,"early cache read")
                spans[key] = spans[key][0],j
            if y.slot in state:
                key = state[y.slot]-stride,1+row
                check(key not in spans and key[0] in fields,"cache output alias")
                spans[key] = j,j
    check(len(spans)==len(fields)*(width+1),"cache lifetimes")
    delayed = {f for f in fields if spans[f,0][1]>=spans[f,width][0]}
    intervals,sizes = {},{}
    for f,size in fields.items():
        rows = width if f in delayed else width-1
        intervals[f] = (spans[f,1][0],len(calls) if f in delayed else
                        max(spans[f,t][1] for t in range(1,width)))
        sizes[f] = rows*padded(size)
    used,where = place(intervals,sizes,sorted(fields,key=lambda f:(-sizes[f],f)))
    check(used<=stride,"cache scratch exceeds bank")
    offsets = {}
    for f,size in fields.items():
        for t in range(width+1):
            off = f if not t or (t==width and f not in delayed) else stride+where[f]+(t-1)*padded(size)
            offsets[f+t*stride] = off
    # Independently check every access, including the handoff of retained rows.
    live = []
    for (f,t),(a,b) in sorted(spans.items(),key=lambda kv:kv[1]):
        if t==width:
            b = len(calls)
        lo = offsets[f+t*stride]
        hi = lo+padded(fields[f])
        live = [(l,h,end) for l,h,end in live if end>=a]
        check(lo%256==0 and hi<=2*stride and all(h<=lo or hi<=l for l,h,_ in live),
              "physical cache alias")
        live.append((lo,hi,b))
    # Copy only fields whose initial value is read after the last write.
    # Restore padding so the E340 raw two-bank audit remains byte-exact.
    finish = []
    for field in sorted(delayed):
        n = fields[field]
        check(n%4==0 and n<=256,"late state requires separate copy")
        src = offsets[field+width*stride]
        finish.append(f"for(uint q=0;q<{n//4};q++)s[{field//4}+q]=s[{src//4}+q];")
    for f,n in sorted(fields.items()):
        check(n%4==0,"cache word size")
        if n!=padded(n) and f<used:
            finish.append(f"for(uint q={(stride+f+n)//4};q<{(stride+f+padded(n))//4};q++)s[q]=0;")
    print("compact bank",stride,"scratch used",used,"late fields",len(delayed),
          "handoff bytes",sum(fields[f] for f in delayed))
    return offsets,"device uint* s=reinterpret_cast<device uint*>(state);"+"".join(finish)
