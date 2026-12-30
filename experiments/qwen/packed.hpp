#pragma once
#include "layout.h"
#include <arm_neon.h>
#include <cstring>

// ARM64 weight-only kernels. Decode eight codes at a time directly into
// FP32 registers. A group never crosses a matrix row.
namespace qref::blocks {
enum Family : unsigned { Tied=1, QKV=2, Out=4, GateUp=8, Down=16 };
#ifdef AIOS_MIXED_MASK
constexpr unsigned mask=AIOS_MIXED_MASK;
#else
constexpr unsigned mask=compiled::bits==8 ? 31u : 0u;
#endif
#ifdef AIOS_SENSITIVITY
constexpr bool sensitivity=true;
#else
constexpr bool sensitivity=false;
#endif
#ifdef AIOS_LAYER_POLICY
constexpr bool layered=true;
using Binding=compiled::Block;
constexpr Binding binding(unsigned layer) { return compiled::bank[layer]; }
#else
constexpr bool layered=false;
struct Binding {
    unsigned mask;
    size_t input,qkv,qnorm,knorm,out,post,gate_up,down;
};
constexpr Binding binding(unsigned layer) {
    size_t b=compiled::layers+layer*compiled::stride;
    return {mask,b+compiled::input,b+compiled::qkv,b+compiled::qnorm,b+compiled::knorm,
            b+compiled::out,b+compiled::post,b+compiled::gate_up,b+compiled::down};
}
#endif
constexpr bool mixed=layered || (mask!=0 && mask!=31);
constexpr unsigned bytes=4+4*compiled::bits;
constexpr size_t length(size_t n,bool high) { return (n/32)*(high ? 36 : 20); }
template<unsigned Bits>
inline const uint8_t* row(const uint16_t* matrix,unsigned r,unsigned width) {
    return reinterpret_cast<const uint8_t*>(matrix)+r*length(width,Bits==8);
}

inline float scale(const uint8_t* b) {
    float s;
    std::memcpy(&s,b,4);
    return s;
}

template<unsigned Bits>
inline int16x8_t unpack(const uint8_t* p) {
    if constexpr (Bits==8)
        return vmovl_s8(vreinterpret_s8_u8(vld1_u8(p)));
    uint32_t word;
    std::memcpy(&word,p,4);
    auto raw=vreinterpret_s8_u8(vcreate_u8(word));
    auto lo=vshr_n_s8(vshl_n_s8(raw,4),4);
    auto hi=vshr_n_s8(raw,4);
    return vmovl_s8(vzip1_s8(lo,hi));
}

template<bool Multiply,unsigned Bits>
inline float decode(const uint8_t* b,unsigned width,const float* x,float* dst) {
    float32x4_t a={},c={};
    for (unsigned j=0;j<width;j+=32,b+=4+4*Bits) {
        float s=scale(b);
        for (unsigned k=0;k<32;k+=8) {
            auto codes=unpack<Bits>(b+4+k/8*Bits);
            auto u=vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(codes))),s);
            auto v=vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(codes)),s);
            if constexpr (Multiply) {
                a=vfmaq_f32(a,u,vld1q_f32(x+j+k));
                c=vfmaq_f32(c,v,vld1q_f32(x+j+k+4));
            } else {
                vst1q_f32(dst+j+k,u);
                vst1q_f32(dst+j+k+4,v);
            }
        }
    }
    return vaddvq_f32(vaddq_f32(a,c));
}
}
