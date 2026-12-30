#include <metal_stdlib>
using namespace metal;

#ifdef STASH
kernel void probe(device const long* ids [[buffer(0)]], device long* copy [[buffer(1)]],
                  uint i [[thread_position_in_grid]]){ copy[i]=ids[i]; }
#else
kernel void probe(
#ifdef GATHER
    device const long* ids [[buffer(0)]], device const float4* table [[buffer(1)]],
    device float4* q [[buffer(4)]], device atomic_uint* err [[buffer(5)]],
    device float4* k [[buffer(6)]], device float4* v [[buffer(7)]],
#endif
    device const float4* rope [[buffer(2)]], constant uint2& range [[buffer(3)]],
    device float4* co [[buffer(8)]], device float4* si [[buffer(9)]],
    uint i [[thread_position_in_grid]]){
    uint rows=range.y;
#ifdef GATHER
    // Each SIMD group copies one head directly into head-major scratch.
    uint lane=i%32, head=i/32%32, r=i/1024;
    long id=ids[r];
    if(id<0 || id>=151936){atomic_store_explicit(err,1u,memory_order_relaxed);return;}
    float4 value=table[uint(id)*1024+head*32+lane];
    if(head<16)q[(head*rows+r)*32+lane]=value;
    else if(head<24)k[((head-16)*rows+r)*32+lane]=value;
    else v[((head-24)*rows+r)*32+lane]=value;
    if(head)return;
#else
    uint lane=i%32,r=i/32;
#endif
    uint off=(range.x+r)*64+lane;
    co[r*32+lane]=rope[off];
    si[r*32+lane]=rope[off+32];
}
#endif
