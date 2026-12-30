#pragma once
// Shared AVX-512F prefill only. Preserve the guest's scalar exp range
// reduction, polynomial and separate roundings (-ffp-contract=off).
__attribute__((target("avx512f"),noinline))
static void gate_product(const unsigned char* a,const unsigned char* b,unsigned char* dst,uint count){
    auto x=reinterpret_cast<const float*>(a);
    auto y=reinterpret_cast<const float*>(b);
    auto z=reinterpret_cast<float*>(dst);
    uint i=0;
    for(;count-i>=8;i+=8){
        auto u=_mm256_loadu_ps(x+i);
        auto v=_mm256_xor_ps(u,_mm256_set1_ps(-0.f));
        // Keep the guest's uncommon saturation and unordered branches.
        if(_mm256_movemask_ps(_mm256_and_ps(_mm256_cmp_ps(v,_mm256_set1_ps(-87.f),_CMP_GE_OQ),
                                             _mm256_cmp_ps(v,_mm256_set1_ps(88.72f),_CMP_LE_OQ)))!=255){
            for(uint j=i;j<i+8;j++)z[j]=(x[j]/(1.f+exp(-x[j])))*y[j];
            continue;
        }
        auto t=_mm512_cvtps_pd(v);
        auto half=_mm512_set1_pd(.5);
        half=_mm512_mask_sub_pd(half,_mm512_cmp_pd_mask(t,_mm512_setzero_pd(),_CMP_LT_OQ),
                                _mm512_setzero_pd(),half);
        auto k=_mm512_roundscale_pd(_mm512_add_pd(
            _mm512_mul_pd(t,_mm512_set1_pd(1.4426950408889634)),half),
            _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        auto r=_mm512_sub_pd(t,_mm512_mul_pd(k,_mm512_set1_pd(.69314718055994531)));
        auto e=_mm512_set1_pd(1./40320);
        constexpr double coefficients[]={1./5040,1./720,1./120,1./24,1./6,1./2,1.,1.};
#pragma GCC unroll 8
        for(double c:coefficients)e=_mm512_add_pd(_mm512_set1_pd(c),_mm512_mul_pd(r,e));
        auto d=_mm256_add_ps(_mm256_set1_ps(1.f),_mm512_cvtpd_ps(_mm512_scalef_pd(e,k)));
        _mm256_storeu_ps(z+i,_mm256_mul_ps(_mm256_div_ps(u,d),_mm256_loadu_ps(y+i)));
    }
    for(;i<count;i++)z[i]=(x[i]/(1.f+exp(-x[i])))*y[i];
}

// Split-half rotary embedding. A nonzero Capacity writes directly into
// the 16-position blocked key cache. Each lane owns one position.
template<uint Heads,uint Depth,uint Capacity=0>
__attribute__((target("avx512f"),noinline))
static void rotate_heads(const unsigned char* src,const unsigned char* cosine,
                         const unsigned char* sine,unsigned char* dst,
                         const unsigned char* position=nullptr,uint* error=nullptr){
    static_assert(Depth%32==0 && Capacity%16==0);
    constexpr uint half=Depth/2;
    auto x=reinterpret_cast<const float*>(src);
    auto c=reinterpret_cast<const float*>(cosine);
    auto s=reinterpret_cast<const float*>(sine);
    auto y=reinterpret_cast<float*>(dst);
    if constexpr(Capacity){
        auto j=*reinterpret_cast<const long*>(position);
        if(j<0 || j>=Capacity){*error=1;return;}
        y+=uint(j)/16*16*Depth+uint(j)%16;
    }
    for(uint h=0;h<Heads;h++){
        for(uint i=0;i<half;i+=16){
            auto a=_mm512_loadu_ps(x+i),b=_mm512_loadu_ps(x+i+half);
            auto neg=_mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(b),_mm512_set1_epi32(0x80000000u)));
            auto lo=_mm512_add_ps(_mm512_mul_ps(a,_mm512_loadu_ps(c+i)),_mm512_mul_ps(neg,_mm512_loadu_ps(s+i)));
            auto hi=_mm512_add_ps(_mm512_mul_ps(b,_mm512_loadu_ps(c+i+half)),_mm512_mul_ps(a,_mm512_loadu_ps(s+i+half)));
            if constexpr(Capacity){
                auto idx=_mm512_set_epi32(240,224,208,192,176,160,144,128,112,96,80,64,48,32,16,0);
                _mm512_i32scatter_ps(y+i*16,idx,lo,4);
                _mm512_i32scatter_ps(y+(i+half)*16,idx,hi,4);
            }else{
                _mm512_storeu_ps(y+i,lo);
                _mm512_storeu_ps(y+i+half,hi);
            }
        }
        x+=Depth;
        if(h+1<Heads)y+=Capacity?Capacity*Depth:Depth;
    }
}
