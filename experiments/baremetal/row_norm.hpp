#pragma once
// AVX-512F trial. Each row keeps its own maximum, prefix and FP32 sum.
// The maximum pass verifies ordered data once, before any row is overwritten
// with probabilities. A NaN can otherwise leave a finite scalar maximum.
#if !defined(AIOS_ZMM) || !defined(AIOS_PEAK)
#error "row normalization needs the vector peak kernel"
#endif

// Alternative exponent reconstruction for nonpositive inputs. Truncating a
// finite value in [-127,0] yields an exactly representable integer exponent.
// Keep the original polynomial and its separate multiply/add roundings.
__attribute__((target("avx512f")))
static inline __m256 row_exp(__m256 v){
    auto x=_mm512_cvtps_pd(v);
    auto under=_mm512_cmp_pd_mask(x,_mm512_set1_pd(-87.),_CMP_LT_OQ);
    x=_mm512_mask_mov_pd(x,under,_mm512_setzero_pd());
    auto k=_mm512_roundscale_pd(_mm512_sub_pd(
        _mm512_mul_pd(x,_mm512_set1_pd(1.4426950408889634)),_mm512_set1_pd(.5)),
        _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
    auto r=_mm512_sub_pd(x,_mm512_mul_pd(k,_mm512_set1_pd(.69314718055994531)));
    auto e=_mm512_set1_pd(1./40320);
    constexpr double coefficients[]={1./5040,1./720,1./120,1./24,1./6,1./2,1.,1.};
    for(double c:coefficients)e=_mm512_add_pd(_mm512_set1_pd(c),_mm512_mul_pd(r,e));
    return _mm512_cvtpd_ps(_mm512_maskz_scalef_pd(~under,e,k));
}

template<uint C,uint Stride,uint Rows,bool Transpose=false,bool Scale=false>
__attribute__((target("avx512f"),noinline))
static void row_norm(float* scores,const uint* live,float scale){
    static_assert(Rows==1 || Rows==2 || Rows==4);
    static_assert(!Transpose || Rows==4);
    uint common=C;
    float peak[Rows],sum[Rows]={};
    for(uint a=0;a<Rows;a++){
        bool ordered;
        float p=scale_peak(scores+a*Stride,live[a],scale,&ordered);
        if(live[a]<C)p=p>-__FLT_MAX__?p:-__FLT_MAX__;
        peak[a]=p;
        if(live[a]<common)common=live[a];
        if(!ordered || !__builtin_isfinite(p))common=0;
    }
    uint t=0;
    auto sums=_mm_setzero_ps();
    for(;t+8<=common;t+=8){
        __m256 e[Rows];
#pragma GCC unroll 4
        for(uint a=0;a<Rows;a++){
            auto s=scores+a*Stride+t;
            auto v=_mm256_sub_ps(_mm256_loadu_ps(s),_mm256_set1_ps(peak[a]));
            e[a]=Scale?row_exp(v):exp_negative(v);
            _mm256_storeu_ps(s,e[a]);
        }
        if constexpr(Transpose){
            // Four query sums advance by one key at a time.
#pragma GCC unroll 2
            for(uint half=0;half<2;half++){
                __m128 x[4];
#pragma GCC unroll 4
                for(uint a=0;a<4;a++)
                    x[a]=half?_mm256_extractf128_ps(e[a],1):_mm256_castps256_ps128(e[a]);
                _MM_TRANSPOSE4_PS(x[0],x[1],x[2],x[3]);
                for(auto v:x)sums=_mm_add_ps(sums,v);
            }
        }else{
#pragma GCC unroll 8
            for(uint i=0;i<8;i++){
#pragma GCC unroll 4
                for(uint a=0;a<Rows;a++)sum[a]+=scores[a*Stride+t+i];
            }
        }
    }
    if constexpr(Transpose)_mm_storeu_ps(sum,sums);
    for(uint a=0;a<Rows;a++){
        float* s=scores+a*Stride;
        float denom=sum[a];
        for(uint i=t;i<live[a];i++){
            s[i]=exp(s[i]-peak[a]);
            denom+=s[i];
        }
        if(peak[a]==-__FLT_MAX__)for(uint i=live[a];i<C;i++)denom+=1.f;
        uint i=0;
        for(;i+16<=live[a];i+=16)
            _mm512_storeu_ps(s+i,_mm512_div_ps(_mm512_loadu_ps(s+i),_mm512_set1_ps(denom)));
        for(;i<live[a];i++)s[i]/=denom;
    }
}
