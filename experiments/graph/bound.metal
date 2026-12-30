#include <metal_stdlib>
using namespace metal;

struct Params {uint heads,kv,d,cap,start,rows,n,parts,m,k;};
struct Tape {
    uint n,limit,eos,seen,count,enabled,vocabSize,capacity,commands;
    uint prompt[64],output[64];
};

// The fallback handles arbitrary supported head groups and widths. Queries
// can alias the final output, so write into separate scratch before copying.
#ifdef GENERAL
kernel void probe(device const float* q [[buffer(0)]],device const float* key [[buffer(1)]],
                  device const float* value [[buffer(2)]],constant Params& z [[buffer(3)]],
                  device float* out [[buffer(4)]],device const float* scale [[buffer(6)]],
                  uint i [[thread_position_in_grid]]){
    uint row=i/32,lane=i%32,head=row/z.rows;
    uint base=(head/(z.heads/z.kv))*z.cap*D;
    uint end=z.start+row%z.rows+1;
    float query[(D+31)/32],sum[(D+31)/32];
    for(uint a=0;a<(D+31)/32;a++){
        uint d=lane+32*a;
        query[a]=d<D?q[row*D+d]:0;
        sum[a]=0;
    }
    float peak=-INFINITY,mass=0;
    for(uint j=0;j<end;j++){
        float dot=0;
        for(uint a=0;a<(D+31)/32;a++){
            uint d=lane+32*a;
            if(d<D)dot+=query[a]*key[base+j*D+d];
        }
        float score=simd_sum(dot)*scale[0];
        float hi=max(peak,score),keep=exp(peak-hi),w=exp(score-hi);
        mass=mass*keep+w;
        for(uint a=0;a<(D+31)/32;a++){
            uint d=lane+32*a;
            if(d<D)sum[a]=sum[a]*keep+value[base+j*D+d]*w;
        }
        peak=hi;
    }
    for(uint a=0;a<(D+31)/32;a++){
        uint d=lane+32*a;
        if(d<D)out[row*D+d]=sum[a]/mass;
    }
}
#elif defined(FEED)
kernel void probe(device const Tape* t [[buffer(0)]],device long* token [[buffer(1)]],
                  device long* pos [[buffer(2)]],constant uint& next [[buffer(3)]]){
    *token=t->output[t->count-1];
    *pos=next;
}
#else
kernel void probe(device const float* x [[buffer(0)]],device float* y [[buffer(4)]],
                  uint i [[thread_position_in_grid]]){y[i]=x[i];}
#endif
