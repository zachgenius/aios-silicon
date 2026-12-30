"""Closed lifetimes for a sequential graph. Views share their backing slot."""
from bisect import insort
from collections import Counter
from ir import check,MAX_BYTES

ALIGN=256


def padded(n):
    return ((n+ALIGN-1)//ALIGN)*ALIGN


def lifetimes(g):
    # -1 = read all inputs, len(calls) = write all outputs.
    born={x.slot:-1 for x in g.inputs.values()}
    last=born.copy()

    def use(v,step):
        check(0<=v.slot<len(g.values) and v.size==g.values[v.slot].size and
              v.dtype==g.values[v.slot].dtype,"invalid view")
        if v.slot not in g.constants:
            check(v.slot in born,"read before write")
            last[v.slot]=step

    for i,(_,args,y,_) in enumerate(g.calls):
        for x in args:
            use(x,i)
        check(y.slot not in born and y.slot not in g.constants and g.values[y.slot]==y,"duplicate write")
        born[y.slot]=last[y.slot]=i
    for x in g.outputs.values():
        use(x,len(g.calls))
    check(set(born).isdisjoint(g.constants) and len(born)+len(g.constants)==len(g.values),
          "invalid slot partition")
    return {k:(start,last[k]) for k,start in born.items()}


def verify(g,plan,encoded,pairs=None):
    """Replay the live set independently of first-fit placement, including I/O."""
    rows=plan["slots"]
    check(len(rows)==len(g.values),"slot count")
    bounds=lifetimes(g)
    start=0
    events={}
    peak=0
    end=plan["constant_bytes"]
    state={}
    stride=0
    if pairs:
        for new,old in pairs.items():
            check(new!=old and new not in state and old not in state and
                  new in bounds and old in bounds and g.values[old].size==g.values[new].size,
                  "invalid state pair")
            state[new]=state[old]=plan["state_base"]+stride
            stride+=padded(g.values[new].size)
        check(plan["state_stride"]==stride and plan["state_bytes"]==2*stride,"state stride")
    for i,(v,r) in enumerate(zip(g.values,rows)):
        off,n=r["offset"],r["bytes"]
        check(v.slot==i and off>=0 and off%ALIGN==0 and n>0,"offset or extent")
        if i in g.constants:
            fmt,size=encoded.get(i,(v.dtype,v.size))
            check((r["storage"],n,off)==(fmt,size,start),"constant span")
            start+=padded(n)
            continue
        check(n==v.size and r["storage"]==v.dtype and off>=plan["constant_bytes"],"activation span")
        if i in state:
            check(off==state[i] and r["persistent"],"state span")
            continue
        end=max(end,off+padded(n))
        first,last=bounds[i]
        check((r["first"],r["last"])==(first,last),"lifetime drift")
        events.setdefault(first,[]).append((1,i))
        events.setdefault(last+1,[]).append((0,i))
    if state:
        check(plan["state_base"]==end,"state overlap")
        end+=stride*2
    check(start==plan["constant_bytes"] and end==plan["arena_bytes"]<=MAX_BYTES,"arena bounds")
    live=set()
    for step in sorted(events):
        for add,i in sorted(events[step]):
            if add:
                live.add(i)
            else:
                live.remove(i)
        edge=used=0
        for off,n in sorted((rows[j]["offset"],padded(rows[j]["bytes"])) for j in live):
            check(edge<=off,"live storage overlap")
            edge=off+n
            used+=n
        peak=max(peak,used)
    check(not live,"unreleased value")
    return peak


def place(intervals,sizes,order):
    # First-fit by address. Occupied ranges may overlap in space only if
    # their dispatch lifetimes are disjoint. Storage overhead is O(slots).
    placed=[]
    offsets={}
    end=0
    for k in order:
        first,last=intervals[k]
        n=sizes[k]
        off=0
        for lo,hi,a,b in placed:
            if off+n<=lo:
                break
            if a<=last and first<=b:
                off=max(off,hi)
        insort(placed,(off,off+n,first,last))
        offsets[k]=off
        end=max(end,off+n)
    return end,offsets


def layout(g,encoded,reuse=True,pairs=None):
    intervals=lifetimes(g)
    rows=[None]*len(g.values)
    start=original=0
    counts=Counter()
    for slot in sorted(g.constants):
        v=g.values[slot]
        fmt,n=encoded.get(slot,(v.dtype,v.size))
        rows[slot]=dict(offset=start,bytes=n,storage=fmt)
        start+=padded(n)
        original+=padded(v.size)
        counts[fmt]+=1
    if pairs:
        for new,old in pairs.items():
            del intervals[old],intervals[new]
    sizes={k:padded(g.values[k].size) for k in intervals}
    separate=sum(sizes.values())
    if reuse:
        order=sorted(intervals,key=lambda k:(-sizes[k],intervals[k][0]-intervals[k][1],k))
        candidates={"chronological":place(intervals,sizes,intervals),
                    "largest_first":place(intervals,sizes,order)}
    else:
        offsets={}
        cursor=0
        for k,n in sizes.items():
            offsets[k]=cursor
            cursor+=n
        candidates={"separate":(cursor,offsets)}
    policy=min(candidates,key=lambda name:candidates[name][0])
    used,offsets=candidates[policy]
    high=start+used
    for k,(first,last) in intervals.items():
        rows[k]=dict(offset=start+offsets[k],bytes=g.values[k].size,
                     storage=g.values[k].dtype,first=first,last=last)
    plan=dict(slots=rows,constant_bytes=start,arena_bytes=high,mutable_bytes=high-start,
              original_constant_bytes=original,original_mutable_bytes=separate,
              formats=dict(counts))
    plan["policy"]=policy
    plan["candidates"]={name:x[0] for name,x in candidates.items()}
    if pairs:
        stride=0
        for new,old in pairs.items():
            for k in (old,new):
                v=g.values[k]
                rows[k]=dict(offset=high+stride,bytes=v.size,storage=v.dtype,persistent=True)
            stride+=padded(g.values[new].size)
        plan.update(state_base=high,state_stride=stride,state_bytes=2*stride,arena_bytes=high+2*stride)
    plan["peak_live_bytes"]=verify(g,plan,encoded,pairs)
    return plan
