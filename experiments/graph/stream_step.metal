// Exact step products. Same K positions per lane and same FP32 reduction
// tree as the frozen worker. Only input reuse and weight addressing change.
#include <metal_stdlib>
using namespace metal;
inline float4 unpack4(ushort4 x) { return as_type<float4>(uint4(x)<<16); }

kernel void probe(device const float4* x [[buffer(0)]],
                  device const ushort4* w [[buffer(1)]],
                  device float* y [[buffer(4)]],
                  uint i [[thread_position_in_grid]]) {
    uint q=i/32, lane=i%32;
#if FRAGMENTS
    // Each ushort4 contains two adjacent output pairs eight rows apart.
    // Four consecutive K elements are two ushort4 words apart.
    uint pair=q%4;
    w+=(q/4)*(4*K)+(pair/2)*8+pair%2;
    float4 a=0,b=0,c=0,d=0;
    for(uint j=lane;j<K/4;j+=32){
        uint offset=(j/2)*32+(j%2)*16;
        float4 v=x[j];
        a=fma(v.xxxx,unpack4(w[offset]),a);
        b=fma(v.yyyy,unpack4(w[offset+2]),b);
        c=fma(v.zzzz,unpack4(w[offset+4]),c);
        d=fma(v.wwww,unpack4(w[offset+6]),d);
    }
    float4 result=simd_sum((a+b)+(c+d));
    if(!lane){
        uint row=q/4*16+pair*2;
        y[row]=result.x; y[row+1]=result.y;
        y[row+8]=result.z; y[row+9]=result.w;
    }
#else
    float4 sums[OUTPUTS];
    for(uint r=0;r<OUTPUTS;r++)sums[r]=0;
    w+=q*OUTPUTS*(K/4);
    for(uint j=lane;j<K/4;j+=32){
        float4 v=x[j];
        for(uint r=0;r<OUTPUTS;r++)
            sums[r]=fma(v,unpack4(w[r*(K/4)+j]),sums[r]);
    }
    for(uint r=0;r<OUTPUTS;r++){
        float4 s=sums[r];
        float value=simd_sum((s.x+s.y)+(s.z+s.w));
        if(!lane)y[q*OUTPUTS+r]=value;
    }
#endif
}
