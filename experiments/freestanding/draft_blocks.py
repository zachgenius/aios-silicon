"""Find skippable residual blocks from typed operations, without model names."""
from ir import check


def find_blocks(g,pairs):
    calls=g.calls
    head,args,_,_=calls[-1]
    check(head=='linear' and len(args)==2 and args[1].slot in g.constants,
          'draft needs a static unbiased projection')
    width=args[0].count
    norms={'layer_norm','rms_scale'}
    norm,_,last,_=calls[-2]
    check(norm in norms and last==args[0] and len(args[1].shape)==2 and
          args[1].shape[1]==width,'draft terminal normalization')
    writers={out.slot:op for op,_,out,_ in calls}
    # Find the incoming residual before each group's key/value appends.
    cuts=[]
    start=None
    for i,(op,inputs,out,_) in enumerate(calls):
        if (op in norms and inputs[0].count==width and
            writers.get(inputs[0].slot) in ('add','embedding')):
            start=i
        if op=='cache_scores':
            check(start is not None,'no residual boundary')
            cuts.append(start)
            start=None
    cuts.append(len(calls)-2)
    check(len(cuts)>2,'too few blocks')
    last_use={v.slot:i for i,(_,operands,_,_) in enumerate(calls) for v in operands}
    blocks=[]
    for a,b in zip(cuts,cuts[1:]):
        source=calls[a][1][0]
        dest=calls[b][1][0]
        block=calls[a:b]
        check(source.shape==dest.shape and source.dtype==dest.dtype=='float32' and
              calls[b-1][2]==dest and calls[b-1][0]=='add','residual geometry')
        check(sum(y.slot in pairs for _,_,y,_ in block)==2 and
              sum(op=='cache_values' for op,_,_,_ in block)==1,'cache grouping')
        # KV outputs are discarded in draft mode. Every other value crossing
        # a skipped region must have been computed outside it or be the residual.
        crossing={v.slot for _,_,v,_ in block if last_use.get(v.slot,-1)>=b}
        check(crossing=={dest.slot},'extra live value across draft block')
        blocks.append((a,b,source,dest))
    return blocks


def render_draft(g,plan,pairs,steps,addr,*,fixed=False):
    if fixed:
        op,args,_,_=g.calls[-1]
        check(op=='linear' and len(args)==2 and args[1].slot in g.constants and
              len(args[1].shape)==2 and args[0].count==args[1].shape[1] and
              args[0].dtype=='float32' and not plan['slots'][args[0].slot].get('persistent') and
              args[0].slot not in g.constants,'deferred head needs a single scratch activation and unbiased static matrix')
    else:
        blocks=find_blocks(g,pairs)
    _,(x,w),_,_=g.calls[-1]
    n,k=w.shape
    dtype=plan['slots'][w.slot]['storage']
    check(dtype in ('bf16','fp16') and 1024<=n and k%16==0,'draft matrix')
    header=[
           f'constexpr uint draftWidth={k},draftVocab={n};',
           f'constexpr bool draftHalf={str(dtype=="fp16").lower()};',
           f'constexpr size_t draftHead={addr(w)},draftHidden={addr(x)};',
    ]
    if fixed:
        check(n>=16384,'too few vocabulary rows for deferred head')
        return ['#define AIOS_DEFER_HEAD 1','#define AIOS_DRAFT_BUCKETS 16384',*header,
                'static void draft_body(unsigned char* m,uint* err,uint,uint){evaluate(m,err,false);}']
    lines=['#define AIOS_DRAFT_SCREEN 1',f'constexpr uint draftDepth={len(blocks)};',*header,
           'static void draft_body(unsigned char* m,uint* err,uint front,uint back){',
           *steps[:blocks[0][0]]]
    for i,(a,b,src,dst) in enumerate(blocks):
        lines.append(f'    if({i}<front || {len(blocks)-i}<=back){{')
        lines.extend(steps[a:b])
        if addr(src)!=addr(dst):
            # These two lifetimes need not overlap in the full program.
            # During a skip, copy in memmove order for overlapping addresses.
            index='j' if addr(dst)<addr(src) else f'{k-1}-j'
            lines.extend(['    }else{',
                          f'        auto to=reinterpret_cast<float*>(m+{addr(dst)});',
                          f'        auto from=reinterpret_cast<const float*>(m+{addr(src)});',
                          f'        for(uint j=0;j<{k};j++)to[{index}]=from[{index}];'])
        lines.append('    }')
    lines.extend([steps[-2],'}'])
    print('draft blocks',len(blocks),'width',k,'vocabulary',n)
    return lines
