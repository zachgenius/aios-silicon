#include <metal_stdlib>
using namespace metal;

// Four contiguous reads and one write per thread, plus a small per-dispatch tag.
kernel void reduce4(device const uint4 *input [[buffer(0)]],
                    device uint *output [[buffer(1)]],
                    constant uint& tag [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
    uint4 v = input[i];
    output[i] = v.x + v.y + v.z + v.w + tag;
}
