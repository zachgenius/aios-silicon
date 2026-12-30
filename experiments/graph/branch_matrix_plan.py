"""E404. Eight branch rows by eight output channels, split the reduction across SIMD groups."""


def geometry(rows,k,pitch):
    if min(rows,k,pitch)<=0 or rows%8 or k%128 or pitch%16 or max(rows,k)*4>pitch:
        raise ValueError("branch matrix shape")
    if 8*pitch>=2**32 or rows*k*2>=2**32:
        raise ValueError("branch matrix extent")
    # Four groups combine one fragment in threadgroup memory for small grids.
    parts=4 if rows<8192 else 1
    return parts,rows//8*parts*32


def lane(i):
    return (i//16)*4+(i//2)%4,(i//8%2)*4+(i%2)*2


def shader(rows,k,pitch):
    parts,n=geometry(rows,k,pitch)
    combine="" if parts==1 else """
        threadgroup float2 partial[128];
        partial[gid%128]=pair;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(part!=0)return;
        pair=(partial[lane]+partial[32+lane])+(partial[64+lane]+partial[96+lane]);
    """
    return f"""(device const float* a [[buffer(0)]],device const bfloat* w [[buffer(1)]],
        device float* o [[buffer(4)]],device atomic_uint* err [[buffer(5)]],
        device const uint* done [[buffer(9)]],uint gid [[thread_position_in_grid]]){{
        constexpr uint parts={parts},inner={k},pitch={pitch//4};
        uint lane=gid%32,part=gid/32%parts,col=gid/(32*parts)*8;
        uint row=(lane/16)*4+(lane/2)%4,offset=(lane/8%2)*4+(lane%2)*2;
        bool live=!done[row];
        simdgroup_float8x8 acc=make_filled_simdgroup_matrix<float,8,8>(0.f);
        for(uint j=part*8;j<inner;j+=parts*8){{
            simdgroup_float8x8 x;
            float2 v=live ? *(device const float2*)(a+row*pitch+j+offset) : float2(0);
            x.thread_elements()[0]=v.x;
            x.thread_elements()[1]=v.y;
            simdgroup_matrix<bfloat,8,8> weight;
            simdgroup_load(weight,w+col*inner+j,inner,ulong2(0),true);
            simdgroup_multiply_accumulate(acc,x,weight,acc);
        }}
        float2 pair=float2(acc.thread_elements()[0],acc.thread_elements()[1]);
        {combine}
        if(live)*(device float2*)(o+row*pitch+col+offset)=pair;
    }}""",n
