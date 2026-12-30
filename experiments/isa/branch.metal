// z.start is the logical query position. z.rows is the reserved suffix per child.
// z.m is the aligned ancestor length. z.k is the scratch pitch in float4s.
#include <metal_stdlib>
using namespace metal;
struct Params {uint heads,kv,d,cap,start,rows,n,parts,m,k;};

#ifdef APPEND
kernel void probe(device const float4* a [[buffer(0)]],device const float4* b [[buffer(1)]],
                  device float4* k [[buffer(2)]],constant Params& z [[buffer(3)]],
                  device float4* v [[buffer(4)]],uint2 id [[thread_position_in_grid]]){
    uint src=id.y*PITCH+id.x;
    uint dst=(id.x/32*z.cap+z.start+id.y*z.rows)*32+id.x%32;
    k[dst]=a[src];v[dst]=b[src];
}
#else
kernel void probe(device const float4* q [[buffer(0)]],device const float4* k [[buffer(1)]],
                  device const float4* v [[buffer(2)]],constant Params& z [[buffer(3)]],
                  device float4* out [[buffer(4)]],device const float* scale [[buffer(6)]],
                  uint2 id [[thread_position_in_grid]]){
    uint g=id.x/32,lane=id.x%32,head=g%z.kv,start=g/z.kv*16;
    uint r=id.y*FAN, n=min(16u,z.n-start);
    bool shared=start<z.m;
    uint base=(head*z.cap+start)*32+lane;
    float alpha=scale[0]*1.4426950408889634f;
    float4 a[FAN],b[FAN],x[FAN],y[FAN];
    float2 s[FAN][16],high[FAN],mass[FAN];
    #pragma clang loop unroll(full)
    for(uint u=0;u<FAN;u++){
        uint off=(r+u)*PITCH+head*64+lane;
        a[u]=q[off];b[u]=q[off+32];high[u]=-INFINITY;mass[u]=0;x[u]=0;y[u]=0;
    }
    #pragma clang loop unroll(full)
    for(uint j=0;j<16;j++)if(j<n){
        uint p=base+j*32;
        float4 common=0;
        if(shared)common=k[p];
        #pragma clang loop unroll(full)
        for(uint u=0;u<FAN;u++){
            float4 key=shared?common:k[p+(r+u)*z.rows*32];
            s[u][j]=simd_sum(float2(dot(a[u],key),dot(b[u],key)))*alpha;
            high[u]=max(high[u],s[u][j]);
        }
    }
    #pragma clang loop unroll(full)
    for(uint j=0;j<16;j++)if(j<n){
        uint p=base+j*32;
        float4 common=0;
        if(shared)common=v[p];
        #pragma clang loop unroll(full)
        for(uint u=0;u<FAN;u++){
            float4 val=shared?common:v[p+(r+u)*z.rows*32];
            float2 w=fast::exp2(s[u][j]-high[u]);
            x[u]+=w.x*val;y[u]+=w.y*val;mass[u]+=w;
        }
    }
    #pragma clang loop unroll(full)
    for(uint u=0;u<FAN;u++){
        device float4* dst=out+(r+u)*z.k;
        dst[g*64+lane]=x[u];dst[g*64+lane+32]=y[u];
        if(!lane){
            device float2* stats=(device float2*)(dst+z.heads*32*z.parts);
            stats[g*2]=float2(high[u].x,mass[u].x);
            stats[g*2+1]=float2(high[u].y,mass[u].y);
        }
    }
}
#endif
