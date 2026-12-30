// One SIMD group owns a segment and two query heads sharing the same KV head.
#include <metal_stdlib>
using namespace metal;
struct Params {uint heads,kv,d,cap,start,rows,n,parts,m,k;};
#ifdef MERGE
kernel void probe(device const float4* input [[buffer(0)]],
                  constant Params& z [[buffer(3)]],device float4* out [[buffer(4)]],
                  uint i [[thread_position_in_grid]]){
    uint lane=i%32,channel=i/32,head=channel/32;
    device const float2* stats=(device const float2*)(input+z.heads*32*z.parts)+head;
    float high=-INFINITY;
    for(uint p=lane;p<z.parts;p+=32)high=max(high,stats[p*z.heads].x);
    high=simd_max(high);
    float4 value=0;
    float mass=0;
    for(uint p=lane;p<z.parts;p+=32){
        float2 t=stats[p*z.heads];
        float w=fast::exp2(t.x-high);
        value+=input[p*z.heads*32+channel]*w;
        mass+=t.y*w;
    }
    value=simd_sum(value);
    mass=simd_sum(mass);
    if(lane==0)out[channel]=value/mass;
}
#else
kernel void probe(device const float4* q [[buffer(0)]],
                  device const CACHE* k [[buffer(1)]],device const CACHE* v [[buffer(2)]],
                  constant Params& z [[buffer(3)]],device float4* out [[buffer(4)]],
                  device const float* scale [[buffer(6)]],uint i [[thread_position_in_grid]]){
    uint g=i/32,lane=i%32,head=g%z.kv,start=g/z.kv*WIDTH;
    uint base=(head*z.cap+start)*32+lane;
    float4 a=q[head*64+lane],b=q[head*64+lane+32];
    float alpha=scale[0]*1.4426950408889634f;
    float2 scores[WIDTH],high=-INFINITY;
    uint n=min(uint(WIDTH),z.n-start);
    #pragma clang loop unroll(full)
    for(uint j=0;j<WIDTH;j++){
        if(j<n){
            float4 x=float4(k[base+j*32]);
            scores[j]=simd_sum(float2(dot(a,x),dot(b,x)))*alpha;
            high=max(high,scores[j]);
        }
    }
    float4 x=0,y=0;
    float2 mass=0;
    #pragma clang loop unroll(full)
    for(uint j=0;j<WIDTH;j++){
        if(j<n){
            float4 val=float4(v[base+j*32]);
            float2 w=fast::exp2(scores[j]-high);
            x+=w.x*val;
            y+=w.y*val;
            mass+=w;
        }
    }
    out[g*64+lane]=x;
    out[g*64+lane+32]=y;
    if(!lane){
        device float2* stats=(device float2*)(out+z.heads*32*z.parts);
        stats[g*2]=float2(high.x,mass.x);
        stats[g*2+1]=float2(high.y,mass.y);
    }
}
#endif
