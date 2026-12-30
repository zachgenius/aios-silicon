#pragma once
// Each consecutive block of sixteen positions shares a row per key feature.
// Vectorize across independent positions, preserving the scalar depth order.
template<uint Depth, uint Capacity, bool LiveOnly>
#ifdef AIOS_ZMM
__attribute__((target("avx512f"),noinline))
#endif
static inline void key_scores(const float* q, const float* k, float* scores, uint live){
    static_assert(Capacity%16==0);
    uint t=0;
#ifdef AIOS_ZMM
    // Four independent blocks amortize the query broadcast. Separate multiply
    // and add must match the original dot, compiled with -ffp-contract=off.
    for(;t+64<=live;t+=64){
        __m512 a=_mm512_setzero_ps(),b=a,c=a,e=a;
        for(uint d=0;d<Depth;d++){
            auto x=_mm512_set1_ps(q[d]);
            auto p=k+t*Depth+d*16;
            a=_mm512_add_ps(a,_mm512_mul_ps(x,_mm512_loadu_ps(p)));
            b=_mm512_add_ps(b,_mm512_mul_ps(x,_mm512_loadu_ps(p+16*Depth)));
            c=_mm512_add_ps(c,_mm512_mul_ps(x,_mm512_loadu_ps(p+32*Depth)));
            e=_mm512_add_ps(e,_mm512_mul_ps(x,_mm512_loadu_ps(p+48*Depth)));
        }
        _mm512_storeu_ps(scores+t,a);
        _mm512_storeu_ps(scores+t+16,b);
        _mm512_storeu_ps(scores+t+32,c);
        _mm512_storeu_ps(scores+t+48,e);
    }
    for(;t<live;t+=16){
        auto mask=__mmask16((1u<<(live-t<16?live-t:16))-1u);
        auto sum=_mm512_setzero_ps();
        for(uint d=0;d<Depth;d++){
            auto keys=_mm512_maskz_loadu_ps(mask,k+t*Depth+d*16);
            sum=_mm512_add_ps(sum,_mm512_mul_ps(_mm512_set1_ps(q[d]),keys));
        }
        _mm512_mask_storeu_ps(scores+t,mask,sum);
    }
    t=live;
#else
    for(;t+16<=live;t+=16){
        float sums[16]={};
        for(uint d=0;d<Depth;d++){
            const float* keys=k+t*Depth+d*16;
            for(uint j=0;j<16;j++)sums[j]+=q[d]*keys[j];
        }
        for(uint j=0;j<16;j++)scores[t+j]=sums[j];
    }
    // Do not consume future positions even if another lane has written them.
    for(uint j=0;t<live;t++,j++){
        float sum=0;
        for(uint d=0;d<Depth;d++)sum+=q[d]*k[(t-j)*Depth+d*16+j];
        scores[t]=sum;
    }
#endif
    if constexpr(!LiveOnly)for(;t<Capacity;t++)scores[t]=0;
}

#ifdef AIOS_ZMM
// Eight independent instances of guest.cpp's exp on (score - maximum).
// Keep double range reduction and each polynomial rounding. Clamp only
// lanes that the scalar implementation would return as zero.
__attribute__((target("avx512f")))
static inline __m256 exp_negative(__m256 v){
    auto x=_mm512_cvtps_pd(v);
    auto under=_mm512_cmp_pd_mask(x,_mm512_set1_pd(-87.),_CMP_LT_OQ);
    x=_mm512_mask_mov_pd(x,under,_mm512_setzero_pd());
    auto k=_mm512_cvttpd_epi32(_mm512_sub_pd(
        _mm512_mul_pd(x,_mm512_set1_pd(1.4426950408889634)),_mm512_set1_pd(.5)));
    auto r=_mm512_sub_pd(x,_mm512_mul_pd(_mm512_cvtepi32_pd(k),_mm512_set1_pd(.69314718055994531)));
    auto e=_mm512_set1_pd(1./40320);
    constexpr double coefficients[]={1./5040,1./720,1./120,1./24,1./6,1./2,1.,1.};
    for(double c:coefficients)e=_mm512_add_pd(_mm512_set1_pd(c),_mm512_mul_pd(r,e));
    auto bits=_mm512_slli_epi64(_mm512_cvtepi32_epi64(_mm256_add_epi32(k,_mm256_set1_epi32(1023))),52);
    return _mm512_cvtpd_ps(_mm512_maskz_mul_pd(~under,e,_mm512_castsi512_pd(bits)));
}
#endif

#ifdef AIOS_PEAK
#include "scale_peak.hpp"
#endif

// The compiler has proved exclusive ownership of the score scratch row.
// Keep the exact depth, denominator and time reduction orders from blocked.
template<uint Depth,uint Capacity,bool NormalizeOnly=false>
#ifdef AIOS_ZMM
__attribute__((target("avx512f"),noinline))
#endif
static inline void normalized_values(float* scores,const float* values,float* dst,
                                     uint live,float scale){
#ifdef AIOS_ZMM
    static_assert(!NormalizeOnly || (Depth%16==0 && Depth<=256));
#else
    static_assert(!NormalizeOnly);
#endif
    float peak=-__builtin_inff(),sum=0;
#ifdef AIOS_PEAK
    if constexpr(NormalizeOnly)peak=scale_peak(scores,live,scale);
    else
#endif
    for(uint t=0;t<live;t++){
        float x=scores[t]*scale+0.f;
        scores[t]=x;
        peak=peak>x?peak:x;
    }
    if(live<Capacity)peak=peak>-__FLT_MAX__?peak:-__FLT_MAX__;
    uint j=0;
#ifdef AIOS_ZMM
    if(__builtin_isfinite(peak)){
        for(;j+8<=live;j+=8){
            auto x=_mm256_sub_ps(_mm256_loadu_ps(scores+j),_mm256_set1_ps(peak));
            if(_mm256_movemask_ps(_mm256_cmp_ps(x,_mm256_setzero_ps(),_CMP_LE_OQ))!=255)break;
            _mm256_storeu_ps(scores+j,exp_negative(x));
            for(uint i=0;i<8;i++)sum+=scores[j+i];
        }
    }
#endif
    for(uint t=j;t<live;t++){
        scores[t]=exp(scores[t]-peak);
        sum+=scores[t];
    }
    if(peak==-__FLT_MAX__)for(uint t=live;t<Capacity;t++)sum+=1.f;
#ifdef AIOS_ZMM
    if constexpr(Depth%16==0 && Depth<=256){
        // Divide before summing values, exactly like the unfused path.
        uint t=0;
        for(;t+16<=live;t+=16)
            _mm512_storeu_ps(scores+t,_mm512_div_ps(_mm512_loadu_ps(scores+t),_mm512_set1_ps(sum)));
        for(;t<live;t++)scores[t]/=sum;
        if constexpr(NormalizeOnly)return;
        __m512 acc[Depth/16]={};
        for(t=0;t<live;t++){
            auto p=_mm512_set1_ps(scores[t]);
            for(uint d=0;d<Depth/16;d++)
                acc[d]=_mm512_add_ps(acc[d],_mm512_mul_ps(p,_mm512_loadu_ps(values+t*Depth+16*d)));
        }
        for(uint d=0;d<Depth/16;d++)_mm512_storeu_ps(dst+16*d,acc[d]);
        return;
    }
#endif
    for(uint d=0;d<Depth;d++)dst[d]=0;
    for(uint t=0;t<live;t++){
        float p=scores[t]/sum;
        for(uint d=0;d<Depth;d++)dst[d]+=p*values[t*Depth+d];
    }
}
