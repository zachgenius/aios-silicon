"""Lower the existing reduction orders onto contiguous BF16 output panels."""
PRELUDE="""#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
"""


def matrix(m,k,tile):
    from dense_codegen import direct_loop
    if tile not in (8,16) or m%tile or k%128:
        raise ValueError("matrix extent")
    loop=direct_loop("bf16",True,m,k,tile//8)
    old=f"src+(col+8*c)*{k}u+j,{k}u,ulong2(0),true"
    if loop.count(old)!=1:
        raise ValueError("weight load")
    loop=loop.replace(old,f"src+(col+8*c)*{k}u+j*8,8").replace("*)b.p;","*)raw;")
    return PRELUDE+f"""
kernel void probe(device float* a [[buffer(0)]],device ushort* raw [[buffer(1)]],
    device float* o [[buffer(4)]],uint i [[thread_position_in_grid]]){{
    constexpr uint T={tile},F=T/8;
    uint row=(i/32/{m//tile}u)*T,col=(i/32%{m//tile}u)*T;
    {loop}
    for(uint u=0;u<F;u++)for(uint v=0;v<F;v++)
        simdgroup_store(acc[u][v],o+(row+u*8)*{m}u+col+v*8,{m}u);
}}
"""


def vector(m,k,width,pitch=0):
    # Each lane still sums K at offsets lane*4 + {0..3}, stride 128.
    # Use the float4 components for four adjacent outputs, keeping four
    # independent accumulators per output. One SIMD group owns four outputs.
    if width not in (1,2,4) or k%128 or m%8 or pitch%16 or (pitch and width!=4):
        raise ValueError("vector extent")
    mask="device const uint* done [[buffer(9)]]," if pitch else ""
    live="if(!done[r])" if pitch else ""
    xstride=pitch//4 or k
    ystride=pitch//4 or m
    # Only the register branch program has a dedicated, reduced dispatch.
    group="uint q=(gid/32)*4;" if pitch else f"""
    uint group=gid/32,panel=group/{m}u,q=(group%{m}u)*4;
    if(q>={m}u)return;
    a+=panel*{width*k}u;
    o+=panel*{width*m}u;"""
    return PRELUDE+f"""
kernel void probe(device const float* a [[buffer(0)]],device const ushort* raw [[buffer(1)]],
    device float* o [[buffer(4)]],{mask}uint gid [[thread_position_in_grid]]){{
    {group}
    uint lane=gid%32;
    auto w=(device const ushort4*)(raw+(q/8)*{8*k}u+(q%8));
    float4 acc[{width}][4];
    for(uint r=0;r<{width};r++)for(uint t=0;t<4;t++)acc[r][t]=0;
    for(uint j=lane;j<{k//4};j+=32){{
        float4 v[4];
        for(uint t=0;t<4;t++)v[t]=as_type<float4>(uint4(w[j*8+t*2])<<16);
        for(uint r=0;r<{width};r++){live}{{
            float4 x=((device const float4*)(a+r*{xstride}u))[j];
            for(uint t=0;t<4;t++)acc[r][t]=fma(x[t],v[t],acc[r][t]);
        }}
    }}
    for(uint r=0;r<{width};r++){live}{{
        float4 z=(acc[r][0]+acc[r][1])+(acc[r][2]+acc[r][3]);
        float4 y=simd_sum(z);
        if(!lane)*(device float4*)(o+r*{ystride}u+q)=y;
    }}
}}
"""
