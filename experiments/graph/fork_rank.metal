#include <metal_stdlib>
using namespace metal;
struct Choice { long id; float score; uint pad; };
struct Query { uint count, width, stop, merge; };

// First pass: top B in each 1024-ID partition. Any discarded ID
// already has B better candidates. Second pass: top B of their union.
kernel void probe(device const float* logits [[buffer(0)]],
                  device Choice* partial [[buffer(1)]],
                  device Choice* output [[buffer(2)]],constant Query& q [[buffer(3)]],
                  uint i [[thread_index_in_threadgroup]],uint group [[threadgroup_position_in_grid]]){
    threadgroup float scores[256];
    threadgroup uint ids[256];
    float previous=INFINITY;
    uint prior=0;
    uint begin=q.merge?0:group*1024;
    uint end=q.merge?q.count:min(q.count,begin+1024);
    for(uint rank=0;rank<q.width;rank++){
        float top=-INFINITY;
        uint id=0xffffffffu;
        for(uint j=begin+i;j<end;j+=256){
            uint t=q.merge?uint(partial[j].id):j;
            float s=q.merge?partial[j].score:logits[j];
            if(t==q.stop || s>previous || (s==previous && t<=prior))continue;
            if(s>top || (s==top && t<id)){ top=s; id=t; }
        }
        scores[i]=top;
        ids[i]=id;
        for(uint step=128;step;step/=2){
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(i<step && (scores[i+step]>scores[i] ||
               (scores[i+step]==scores[i] && ids[i+step]<ids[i]))){
                scores[i]=scores[i+step];
                ids[i]=ids[i+step];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        previous=scores[0];
        prior=ids[0];
        if(i==0){
            Choice item={long(prior),previous,0};
            if(q.merge)output[rank]=item;
            else partial[group*q.width+rank]=item;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
