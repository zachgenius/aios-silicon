#include <metal_stdlib>
using namespace metal;

struct History { uint n,ids[64]; };
inline uint token(uint q,device const History* h){
    return q<BASE ? q : h->ids[q-BASE];
}

#ifdef PROJECT
kernel void probe(device const float4* x [[buffer(0)]],
                  device const ushort4* w [[buffer(1)]],
                  device const History* h [[buffer(2)]],
                  device float* scores [[buffer(3)]],
                  uint gid [[thread_position_in_grid]]) {
    uint q=gid/32,lane=gid%32;
    if(q>=BASE+HISTORY*h->n)return;
    uint id=token(q,h);
    float4 z=0;
    for(uint j=lane;j<WIDTH/4;j+=32){
        float4 v=as_type<float4>(uint4(w[id*(WIDTH/4)+j])<<16);
        z=fma(x[j],v,z);
    }
    float result=simd_sum((z.x+z.y)+(z.z+z.w));
    if(!lane)scores[q]=result;
}
#else
kernel void probe(device const float* scores [[buffer(0)]],
                  device uint* output [[buffer(1)]],
                  device const History* h [[buffer(2)]],
                  device atomic_uint* error [[buffer(3)]],
                  uint i [[thread_index_in_threadgroup]]) {
    threadgroup float scoresByLane[256];
    threadgroup uint tokens[256];
    float best=-INFINITY;
    uint id=0;
    for(uint q=i;q<BASE+HISTORY*h->n;q+=256){
        float v=scores[q];
        uint t=token(q,h);
        if(!isfinite(v))atomic_store_explicit(error,1u,memory_order_relaxed);
        if(v>best || (v==best && t<id)){best=v;id=t;}
    }
    scoresByLane[i]=best;
    tokens[i]=id;
    for(uint d=128;d;d/=2){
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(i<d && (scoresByLane[i+d]>scoresByLane[i] ||
                   (scoresByLane[i+d]==scoresByLane[i] && tokens[i+d]<tokens[i]))){
            tokens[i]=tokens[i+d];
            scoresByLane[i]=scoresByLane[i+d];
        }
    }
    if(!i)*output=tokens[0];
}
#endif
