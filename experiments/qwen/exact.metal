#include <metal_stdlib>
using namespace metal;
struct Query { uint a[5], target, matches; };

// Five bits give exactly one lane per assignment on this device.
// The first input corresponds to the most significant bit of the answer.
kernel void subsets(device Query* queries [[buffer(0)]],
                    uint group [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    device Query& q=queries[group];
    uint total=0;
    for (uint i=0;i<5;++i) total+=q.a[i]*((lane>>(4-i))&1u);
    // Distinct lanes contribute disjoint powers of two, including bit 31.
    uint word=simd_sum(total==q.target ? (1u<<lane) : 0u);
    if (!lane) q.matches=word;
}
