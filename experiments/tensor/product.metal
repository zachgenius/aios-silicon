#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;

// One SIMD group computes the entire output. The innermost extent comes first.
kernel void product(device half *a [[buffer(0)]],
                    device half *b [[buffer(1)]],
                    device float *c [[buffer(2)]]) {
    constexpr int m = 32, n = 32, k = 64;
    auto left = tensor(a, dextents<int, 2>(k, m), array<int, 2>{1, k});
    auto right = tensor(b, dextents<int, 2>(n, k), array<int, 2>{1, n});
    auto dest = tensor(c, dextents<int, 2>(n, m), array<int, 2>{1, n});
    constexpr auto tile = matmul2d_descriptor(m, n, k);
    matmul2d<tile, execution_simdgroup> multiply;
    multiply.run(left, right, dest);
}
