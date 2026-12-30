// Both append sources are in the graph arena and the destinations are distinct KV buffers.
#include <metal_stdlib>
using namespace metal;
struct Params {uint heads,kv,d,cap,start,rows,n,parts,m,k;};
kernel void probe(device const float* a [[buffer(0)]],device const float* b [[buffer(1)]],
                  device float* key [[buffer(2)]],constant Params& z [[buffer(3)]],
                  device float* value [[buffer(4)]],uint i [[thread_position_in_grid]]){
    uint stride=z.rows*z.d;
    uint dst=(i/stride*z.cap+z.start)*z.d+i%stride;
    key[dst]=a[i];
    value[dst]=b[i];
}
