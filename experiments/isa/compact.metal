#include <metal_stdlib>
using namespace metal;

#ifdef HOT
// One row. On a miss the six archived projections/norms run at their original widths.
// Grid arguments are triples of uint, packed at 12-byte strides.
kernel void probe(device const long *id [[buffer(0)]], device const float4 *table [[buffer(1)]],
                  device uint *grid [[buffer(2)]], device float4 *q [[buffer(4)]],
                  device atomic_uint *err [[buffer(5)]], device float4 *k [[buffer(6)]],
                  device float4 *v [[buffer(7)]], uint i [[thread_position_in_grid]]){
    long token=id[0];
    if(token<0 || token>=151936)atomic_store_explicit(err,1u,memory_order_relaxed);
    bool hit=token>=0 && token<1024;
    if(i<6){
        constexpr uint groups[]={1,512,4,256,2,256};
        grid[3*i]=hit?0:groups[i];
        grid[3*i+1]=grid[3*i+2]=1;
    }
    if(!hit)return;
    float4 x=table[uint(token)*1024+i];
    if(i<512)q[i]=x;
    else if(i<768)k[i-512]=x;
    else v[i-768]=x;
}
#else
struct Params {uint heads,kv,d,cap,start,rows,n,parts,m,k;};
// Rotate each pair once, consuming precomputed trig without writing a scratch row.
// Q stays local to the graph. K and V go directly to their final cache addresses.
kernel void probe(device const float4 *q [[buffer(0)]], device const float4 *k [[buffer(1)]],
                  device const float4 *v [[buffer(2)]], constant Params& z [[buffer(3)]],
                  device float4 *out [[buffer(4)]], device float4 *keys [[buffer(6)]],
                  device float4 *values [[buffer(7)]], device const float4 *trig [[buffer(8)]],
                  uint i [[thread_position_in_grid]]){
    uint lane=i%16, row=i/16%z.rows, head=i/(16*z.rows);
    uint src=(head%16*z.rows+row)*32+lane;
    uint p=z.start+row, t=p*64+lane;
    float4 a=head<16?q[src]:k[src], b=head<16?q[src+16]:k[src+16];
    float4 lo=a*trig[t]+(-b)*trig[t+32], hi=b*trig[t+16]+a*trig[t+48];
    if(head<16){out[src]=lo;out[src+16]=hi;return;}
    uint dest=((head-16)*z.cap+p)*32+lane;
    keys[dest]=lo;keys[dest+16]=hi;
    values[dest]=v[src];values[dest+16]=v[src+16];
}
#endif
