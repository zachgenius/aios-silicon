// Stage a row-major activation once for every set of matrix consumers.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
kernel void probe(device const float* a [[buffer(0)]], constant uint& depth [[buffer(3)]],
                  device float4* out [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    uint g=i/32, start=(g/(depth/8))*16*depth+(g%(depth/8))*8;
    simdgroup_float8x8 lo,hi;
    simdgroup_load(lo,a+start,depth);
    simdgroup_load(hi,a+start+8*depth,depth);
    out[i]=float4(lo.thread_elements()[0],lo.thread_elements()[1],
                  hi.thread_elements()[0],hi.thread_elements()[1]);
}
