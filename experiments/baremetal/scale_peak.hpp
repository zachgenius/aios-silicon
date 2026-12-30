#pragma once
// Selected by the link target for full groups in shared prefill only.
// Both variants use AVX-512F. The partial tail never touches a masked score.
#if !defined(AIOS_ZMM) || (AIOS_PEAK != 1 && AIOS_PEAK != 2)
#error "invalid shared peak kernel"
#endif
__attribute__((target("avx512f")))
static inline float scale_peak(float* scores,uint live,float scale,bool* ordered=nullptr){
    auto factor=_mm512_set1_ps(scale);
    auto zero=_mm512_setzero_ps();
    auto best=_mm512_set1_ps(-__builtin_inff());
    __mmask16 unordered=0;
    uint t=0;
    for(;t+16<=live;t+=16){
        auto x=_mm512_loadu_ps(scores+t);
#if AIOS_PEAK == 2
        __mmask16 invalid;
        asm("vmulps %[factor],%[x],%[x]\n\t"
            "vaddps %[zero],%[x],%[x]\n\t"
            "vcmpunordps %[x],%[x],%[invalid]\n\t"
            "vmaxps %[x],%[best],%[best]"
            :[x]"+&v"(x),[best]"+v"(best),[invalid]"=k"(invalid)
            :[factor]"v"(factor),[zero]"v"(zero));
        unordered|=invalid;
#else
        x=_mm512_add_ps(_mm512_mul_ps(x,factor),zero);
        unordered|=_mm512_cmp_ps_mask(x,x,_CMP_UNORD_Q);
        best=_mm512_max_ps(best,x);
#endif
        _mm512_storeu_ps(scores+t,x);
    }
    // The scalar comparison takes its right operand on unordered inputs.
    // Replay the comparisons on already scaled data if a vector saw a NaN.
    float peak=-__builtin_inff();
    if(unordered){
        for(uint i=0;i<t;i++)peak=peak>scores[i]?peak:scores[i];
    }else if(t){
        peak=_mm512_reduce_max_ps(best);
    }
    if(ordered)*ordered=!unordered;
    for(;t<live;t++){
        float x=scores[t]*scale+0.f;
        scores[t]=x;
        if(ordered && __builtin_isnan(x))*ordered=false;
        peak=peak>x?peak:x;
    }
    return peak;
}
