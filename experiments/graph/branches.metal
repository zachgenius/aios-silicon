// The dense program owns one row per distinct prefix. Preserve the original
// 16-key reduction order by restoring four private sequences at attention.
#include <metal_stdlib>
using namespace metal;
struct Layout { uint node[256], owner[256]; };
struct Params {uint heads,kv,d,cap,start,rows,n,parts,m,stride;};
#ifdef EXPAND
kernel void probe(device const float4* k [[buffer(0)]],
                  device const float4* v [[buffer(1)]],
                  device float4* keys [[buffer(2)]],
                  device float4* values [[buffer(4)]],
                  constant Params& z [[buffer(3)]],
                  constant Layout& layout [[buffer(7)]],
                  device const float4* q [[buffer(8)]],
                  device float4* queries [[buffer(9)]],
                  uint i [[thread_position_in_grid]]) {
    uint span=z.rows*32, head=i/span, col=i%span;
    uint src=layout.node[col/32]*32+i%32;
    keys[i]=k[head*8192+src];
    values[i]=v[head*8192+src];
    queries[i]=q[head*8192+src];
    queries[i+8*span]=q[(head+8)*8192+src];
}
#else
kernel void probe(device const float4* input [[buffer(0)]],
                  device float4* out [[buffer(4)]],
                  constant Params& z [[buffer(3)]],
                  constant Layout& layout [[buffer(7)]],
                  uint i [[thread_position_in_grid]]) {
    uint src=(i/8192)*z.rows*32+layout.owner[(i/32)%256]*32+i%32;
    device const float2* stats=(device const float2*)(input+16*z.rows*32);
    out[i]=input[src]/stats[src/32].y;
}
#endif
