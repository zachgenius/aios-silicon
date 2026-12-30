#pragma once
// Pair two positions so the low and high BF16 halves of one broadcast
// feed adjacent, independent accumulation chains. All 16 residues survive.
template<uint K>
__attribute__((target("avx512f")))
static void pack_pair(const float* src,float* dst){
    const auto pick=_mm512_setr_epi32(0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30);
    const auto odds=_mm512_add_epi32(pick,_mm512_set1_epi32(1));
    for(uint j=0;j<K;j+=16){
        auto a=_mm512_loadu_ps(src+j),b=_mm512_loadu_ps(src+promptStride/4+j);
        _mm512_store_ps(dst+2*j,_mm512_permutex2var_ps(a,pick,b));
        _mm512_store_ps(dst+2*j+16,_mm512_permutex2var_ps(a,odds,b));
    }
}

template<uint K,uint L,bool stream>
__attribute__((target("avx512f"),noinline))
static void paired_rows(const float* x,const unsigned short* w,float* dst){
    __m512 even[4][L]={},odd[4][L]={};
    for(uint j=0;j<K;j+=16){
        __m512 a[L],b[L];
        if constexpr(!stream){
#pragma GCC unroll 3
            for(uint l=0;l<L;l++){
                a[l]=_mm512_load_ps(x+2*(l*K+j));
                b[l]=_mm512_load_ps(x+2*(l*K+j)+16);
                asm("" : "+v"(a[l]),"+v"(b[l]));
            }
        }
#pragma GCC unroll 4
        for(uint r=0;r<4;r++){
            auto both=_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)(w+r*K+j)));
            asm("" : "+v"(both));
            auto lo=_mm512_castsi512_ps(_mm512_slli_epi32(both,16));
            // 24 sums + six inputs + two weights fill all ZMM registers.
            // Split the high half without reserving a register for a mask.
            auto upper=_mm512_srli_epi32(both,16);
            asm("" : "+v"(upper));
            auto hi=_mm512_castsi512_ps(_mm512_slli_epi32(upper,16));
            if constexpr(stream){
                asm volatile(""::"v"(lo),"v"(hi));
            }else{
#pragma GCC unroll 3
                for(uint l=0;l<L;l++){
                    even[r][l]=_mm512_fmadd_ps(lo,a[l],even[r][l]);
                    odd[r][l]=_mm512_fmadd_ps(hi,b[l],odd[r][l]);
                }
            }
        }
    }
    if constexpr(!stream){
#pragma GCC unroll 4
        for(uint r=0;r<4;r++){
#pragma GCC unroll 3
            for(uint l=0;l<L;l++){
                auto a=even[r][l],b=odd[r][l];
                // Depth pairs 0+8, then 0+4, then 0+1 and finally 0+2.
                auto c=_mm512_add_ps(_mm512_shuffle_f32x4(a,b,0x88),_mm512_shuffle_f32x4(a,b,0xdd));
                c=_mm512_add_ps(c,_mm512_shuffle_ps(c,c,0x4e));
                auto d=_mm256_add_ps(_mm512_castps512_ps256(c),
                    _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(c),1)));
                auto s=_mm256_add_ps(d,_mm256_shuffle_ps(d,d,0xb1));
                dst[32*r+2*l]=_mm_cvtss_f32(_mm256_castps256_ps128(s));
                dst[32*r+2*l+1]=_mm_cvtss_f32(_mm256_extractf128_ps(s,1));
            }
        }
    }
}

template<uint N,uint K,bool stream>
static void paired_compute(const unsigned short* w){
    parallel_rows<N>([&](uint r){
        if(r%4)return;
        for(uint t=0;t<24;t+=6)
            paired_rows<K,3,stream>(packed_input+t*K,w+size_t(r)*K,packed_output+32*r+t);
        for(uint t=24;t<32;t+=4)
            paired_rows<K,2,stream>(packed_input+t*K,w+size_t(r)*K,packed_output+32*r+t);
    });
}
