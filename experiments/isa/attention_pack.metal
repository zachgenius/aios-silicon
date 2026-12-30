// Store lane-local pairs for K transpose and V in the same compact prefix order.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
struct Params {uint heads,kv,d,cap,start,rows,n,parts,m,k;};
kernel void probe(device const float* keys [[buffer(0)]],
                  device const float* values [[buffer(1)]],
                  device float2* packedV [[buffer(2)]],
                  constant Params& z [[buffer(3)]],
                  device float2* packedK [[buffer(4)]],
                  uint i [[thread_position_in_grid]]){
    uint tile=i/32,head=tile/(z.n*2),pos=(tile/16*8)%z.n,d=tile%16*8;
    uint base=(head*z.cap+pos)*128+d;
    simdgroup_float8x8 k,v;
    simdgroup_load(k,keys+base,128,ulong2(0),true);
    simdgroup_load(v,values+base,128);
    packedK[i]=float2(k.thread_elements()[0],k.thread_elements()[1]);
    packedV[i]=float2(v.thread_elements()[0],v.thread_elements()[1]);
}
