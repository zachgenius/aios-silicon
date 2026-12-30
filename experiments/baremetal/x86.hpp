#pragma once
/* GCC freestanding headers omit the declarations used by unused _mm_malloc helpers. */
extern "C" void* malloc(__SIZE_TYPE__) noexcept;
extern "C" void free(void*) noexcept;
#include <immintrin.h>

// Shifting the exponent into the FP32 field and multiplying by 2^112
// handles half subnormals as well. Preserve infinities and NaNs separately.
static inline __m128 widen_half(__m128i h){
    auto mag = _mm_and_si128(h,_mm_set1_epi32(0x7fff));
    auto special = _mm_cmpgt_epi32(mag,_mm_set1_epi32(0x7bff));
    auto bits = _mm_slli_epi32(mag,13);
    auto normal = _mm_mul_ps(_mm_castsi128_ps(bits),_mm_set1_ps(0x1p112f));
    auto value = _mm_or_si128(_mm_andnot_si128(special,_mm_castps_si128(normal)),
        _mm_and_si128(special,_mm_or_si128(bits,_mm_set1_epi32(0x7f800000))));
    return _mm_castsi128_ps(_mm_or_si128(value,_mm_slli_epi32(_mm_and_si128(h,_mm_set1_epi32(0x8000)),16)));
}
struct Half {
    const unsigned short* p;
    float operator[](uint i) const {return _mm_cvtss_f32(widen_half(_mm_cvtsi32_si128(p[i])));}
};
template<uint N,bool fp16>
static inline __attribute__((always_inline)) float dot_body(const float* x,const unsigned short* w){
    static_assert(N && N%16==0);
#ifdef AIOS_AVX2
    __m256 a=_mm256_setzero_ps(), b=a;
    for(uint i=0;i<N;i+=16){
        for(uint j=0;j<16;j+=8){
            auto packed=_mm_loadu_si128((const __m128i*)(w+i+j));
            auto v=fp16 ? _mm256_cvtph_ps(packed) :
                _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(packed),16));
            auto& acc=j?b:a;
            acc=_mm256_fmadd_ps(v,_mm256_loadu_ps(x+i+j),acc);
        }
    }
    auto pair=_mm256_add_ps(a,b);
    auto sum=_mm_add_ps(_mm256_castps256_ps128(pair),_mm256_extractf128_ps(pair,1));
#else
    __m128 acc[4]={};
    for(uint i=0;i<N;i+=16){
        for(uint j=0;j<4;j++){
            auto packed=_mm_loadl_epi64((const __m128i*)(w+i+4*j));
            auto z=_mm_setzero_si128();
            auto v=fp16 ? widen_half(_mm_unpacklo_epi16(packed,z)) :
                _mm_castsi128_ps(_mm_unpacklo_epi16(z,packed));
            acc[j]=_mm_add_ps(acc[j],_mm_mul_ps(v,_mm_loadu_ps(x+i+4*j)));
        }
    }
    auto sum=_mm_add_ps(_mm_add_ps(acc[0],acc[1]),_mm_add_ps(acc[2],acc[3]));
#endif
    auto pairs=_mm_add_ps(sum,_mm_shuffle_ps(sum,sum,0xb1));
    return _mm_cvtss_f32(_mm_add_ss(pairs,_mm_movehl_ps(pairs,pairs)));
}
