#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// The same FP32 -> FP16 producer and FP32 rescaled consumer bound both paths.
kernel void produce(device const float* src [[buffer(0)]], device half* dst [[buffer(1)]],
                    uint i [[thread_position_in_grid]]) { dst[i]=half(src[i]); }

kernel void tiled(device const half* w [[buffer(0)]], device const half* x [[buffer(1)]],
                  device float* y [[buffer(2)]], uint2 g [[threadgroup_position_in_grid]]) {
    const uint row=g.y*16, col=g.x*16;
    simdgroup_float8x8 c00=make_filled_simdgroup_matrix<float,8,8>(0.f);
    simdgroup_float8x8 c01=c00,c10=c00,c11=c00;
    for(uint k=0;k<1024;k+=8) {
        simdgroup_half8x8 a0,a1,b0,b1;
        simdgroup_load(a0,w+row*1024+k,1024);
        simdgroup_load(a1,w+(row+8)*1024+k,1024);
        simdgroup_load(b0,x+k*64+col,64);
        simdgroup_load(b1,x+k*64+col+8,64);
        simdgroup_multiply_accumulate(c00,a0,b0,c00);
        simdgroup_multiply_accumulate(c01,a0,b1,c01);
        simdgroup_multiply_accumulate(c10,a1,b0,c10);
        simdgroup_multiply_accumulate(c11,a1,b1,c11);
    }
    y+=row*64+col;
    simdgroup_store(c00,y,64);
    simdgroup_store(c01,y+8,64);
    simdgroup_store(c10,y+512,64);
    simdgroup_store(c11,y+520,64);
}
kernel void recover_float(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) { dst[i]=src[i]/1024.f; }
kernel void recover_half(device const half* src [[buffer(0)]], device float* dst [[buffer(1)]],
                         uint i [[thread_position_in_grid]]) { dst[i]=float(src[i])/1024.f; }
