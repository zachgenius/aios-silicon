// Vectorized head-major layout for live rows. The physical stride stays
// 256 so the intervening attention program keeps its verified buffer ABI.
#include <metal_stdlib>
using namespace metal;

kernel void probe(device const float4* a [[buffer(0)]],
#if ROTATE
                  device const float4* cosine [[buffer(1)]],
                  device const float4* sine [[buffer(2)]],
                  constant uint& heads [[buffer(3)]],
#endif
                  device float4* o [[buffer(4)]],
                  uint i [[thread_position_in_grid]]) {
#if !ROTATE
    constexpr uint heads=HEADS;
#endif
    uint row=i/(heads*32), head=(i/32)%heads, channel=i%32;
    uint j=(head*256+row)*32+channel;
#if ROTATE
    float4 other=a[j^16u];
    o[j]=a[j]*cosine[row*32+channel]+(channel<16?-other:other)*sine[row*32+channel];
#elif REVERSE
    o[i]=a[j];
#else
    o[j]=a[i];
#endif
}
