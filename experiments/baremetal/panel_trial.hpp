#pragma once
// Linux diagnostic only. Both runs use identical depth cuts and partial sums.
// Compare widening once into a bounded local panel with re-reading BF16.
template<uint K,uint R,uint B,uint L,bool Pack>
static __attribute__((noinline,target("avx512f"))) void chunk(
    const float* x,const unsigned short* w,const __m512* expanded,__m512* partial){
    constexpr size_t stride=promptStride/sizeof(float);
    __m512 a[L][R];
    for(uint l=0;l<L;l++)for(uint r=0;r<R;r++)a[l][r]=partial[l*R+r];
    for(uint j=0;j<B;j+=16){
        __m512 weight[R];
        for(uint r=0;r<R;r++){
            if constexpr(Pack)weight[r]=expanded[j/16*R+r];
            else{
                auto v=_mm256_loadu_si256((const __m256i*)(w+r*K+j));
                weight[r]=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(v),16));
            }
        }
        for(uint l=0;l<L;l++){
            auto v=_mm512_loadu_ps(x+l*stride+j);
            asm("" : "+v"(v));
            for(uint r=0;r<R;r++)a[l][r]=_mm512_fmadd_ps(weight[r],v,a[l][r]);
        }
    }
    for(uint l=0;l<L;l++)for(uint r=0;r<R;r++)partial[l*R+r]=a[l][r];
}

template<uint K,uint R,uint B,bool Pack>
static __attribute__((noinline,target("avx512f"))) void panel_trial(
    const float* x,const unsigned short* w,float* y){
    static_assert(K%B==0 && B%16==0 && B<=512 && (R==3 || R==4));
    constexpr size_t stride=promptStride/sizeof(float);
    __m512 expanded[R*B/16],partial[R*32]={};
    for(uint k=0;k<K;k+=B){
        if constexpr(Pack){
            for(uint j=0;j<B;j+=16)for(uint r=0;r<R;r++){
                auto u=_mm256_loadu_si256((const __m256i*)(w+r*K+k+j));
                expanded[j/16*R+r]=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(u),16));
            }
        }
        if constexpr(R==3){
            for(uint t=0;t<32;t+=8)
                chunk<K,R,B,8,Pack>(x+k+t*stride,w+k,expanded,partial+t*R);
        }else{
            for(uint t=0;t<24;t+=6)
                chunk<K,R,B,6,Pack>(x+k+t*stride,w+k,expanded,partial+t*R);
            for(uint t=24;t<32;t+=4)
                chunk<K,R,B,4,Pack>(x+k+t*stride,w+k,expanded,partial+t*R);
        }
    }
    for(uint t=0;t<32;t++)for(uint r=0;r<R;r++){
        auto z=partial[t*R+r];
        auto pair=_mm256_add_ps(_mm512_castps512_ps256(z),
            _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(z),1)));
        auto v=_mm_add_ps(_mm256_castps256_ps128(pair),_mm256_extractf128_ps(pair,1));
        auto s=_mm_add_ps(v,_mm_shuffle_ps(v,v,0xb1));
        y[t*stride+r]=_mm_cvtss_f32(_mm_add_ss(s,_mm_movehl_ps(s,s)));
    }
}
