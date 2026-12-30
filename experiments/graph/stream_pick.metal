// Two passes, each SIMD group owns one independent subset of the scores.
#include <metal_stdlib>
using namespace metal;
struct Tape {
    uint n,limit,eos,seen,count,enabled,vocabSize,capacity,commands;
    uint prompt[64],output[64];
};
struct Best { float score; uint index; };
kernel void probe(device const float* scores [[buffer(0)]],device Tape* t [[buffer(1)]],
                  device atomic_uint* error [[buffer(2)]],device Best* partial [[buffer(3)]],
                  uint i [[thread_position_in_grid]]) {
    if(t->count && t->output[t->count-1]==t->eos)return;
    float top=-INFINITY;
    uint id=0xffffffffu;
#if FINAL
    for(uint j=i;j<256;j+=32){
        Best b=partial[j];
        if(b.score>top || (b.score==top && b.index<id)){top=b.score;id=b.index;}
    }
#else
    for(uint j=i;j<t->vocabSize;j+=8192){
        float v=scores[j];
        if(!isfinite(v))atomic_store_explicit(error,1u,memory_order_relaxed);
        if(v>top){top=v;id=j;}
    }
#endif
    float peak=simd_max(top);
    uint first=simd_min(top==peak?id:0xffffffffu);
#if FINAL
    if(!i && t->count<t->limit){
        // A later feed may run before the host can observe the error flag.
        // Keep the speculative index in range even for an entirely invalid row.
        t->output[t->count]=first<t->vocabSize?first:0u;
        t->count++;
    }
#else
    if(i%32==0)partial[i/32]=Best{peak,first};
#endif
}
