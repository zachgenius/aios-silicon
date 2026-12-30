// Finish split attention from independent unnormalized vectors and row statistics.
#include <metal_stdlib>
using namespace metal;
struct Params {uint heads,kv,d,cap,start,rows,n,parts,m,k;};
kernel void probe(device const float4* input [[buffer(0)]],
                  constant Params& z [[buffer(3)]],
                  device float4* out [[buffer(4)]],
                  uint i [[thread_position_in_grid]]){
    uint rows=z.heads*z.rows;
    device const float2* stats=(device const float2*)(input+rows*32*z.parts)+i/32;
    float peak=-INFINITY;
    for(uint p=0;p<z.parts;p++)peak=max(peak,stats[p*rows].x);
    float4 value=0;
    float mass=0;
    for(uint p=0;p<z.parts;p++){
        float2 s=stats[p*rows];
        float weight=exp(s.x-peak);
        mass+=s.y*weight;
        value+=input[p*rows*32+i]*weight;
    }
    out[i]=value/mass;
}
