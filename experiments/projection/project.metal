#include <metal_stdlib>
using namespace metal;
struct Q8 { half d; char q[32]; };
static_assert(sizeof(Q8) == 34, "GGUF Q8_0 block size");

// Each SIMD group computes one row. A lane handles two complete blocks.
kernel void project(device const Q8 *w [[buffer(0)]],
                    constant Q8 *x [[buffer(1)]],
                    device float *y [[buffer(2)]],
                    uint row [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    float acc = 0;
    for (uint b = lane; b < 64; b += 32) {
        device const Q8& a = w[row * 64 + b];
        int s = 0;
        #pragma unroll
        for (uint k = 0; k < 32; ++k)
            s += int(a.q[k]) * int(x[b].q[k]);
        acc += float(s) * (float(a.d) * float(x[b].d));
    }
    float sum = simd_sum(acc);
    if (lane == 0) y[row] = sum;
}
