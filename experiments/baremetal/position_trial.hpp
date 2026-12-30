#pragma once
// Linux-only experiment. Shared by one synchronous publisher and its workers.
// Keep all scratch outside the guest and report its size explicitly.
using ClockWord = unsigned long long;
ClockWord position_stats[6];
alignas(64) static float packed_input[32*MAX_INPUT],packed_output[32*MAX_OUTPUT];

static inline ClockWord position_tick(){
    if constexpr(!PROFILE_POSITIONS)return 0;
    _mm_lfence();
    auto now=__rdtsc();
    _mm_lfence();
    return now;
}

// Transpose in 4x4 blocks. The packed row pitch is 16 for inputs, 32 for results.
template<uint S,uint D>
static inline void transpose4(const float* src,float* dst){
    auto a=_mm_loadu_ps(src),b=_mm_loadu_ps(src+S);
    auto c=_mm_loadu_ps(src+2*S),d=_mm_loadu_ps(src+3*S);
    _MM_TRANSPOSE4_PS(a,b,c,d);
    _mm_storeu_ps(dst,a); _mm_storeu_ps(dst+D,b);
    _mm_storeu_ps(dst+2*D,c); _mm_storeu_ps(dst+3*D,d);
}

// Sixteen independent positions per vector. Each depth residue has its own
// accumulator, so a lane sees the same FMA and addition tree as dot_body.
template<uint K,bool weights_only>
__attribute__((target("avx512f"),noinline))
static void position_row(const float* x,const unsigned short* w,float* dst){
    __m512 sums[16]={};
    for(uint j=0;j<K;j+=16){
#pragma GCC unroll 8
        for(uint i=0;i<16;i+=2){
            unsigned pair;
            __builtin_memcpy(&pair,w+j+i,4);
            auto both=_mm512_set1_epi32(pair);
            asm("" : "+v"(both));
            auto a=_mm512_castsi512_ps(_mm512_slli_epi32(both,16));
            auto b=_mm512_castsi512_ps(_mm512_and_si512(both,_mm512_set1_epi32(0xffff0000)));
            if constexpr(weights_only){
                asm volatile(""::"v"(a),"v"(b));
            }else{
                sums[i]=_mm512_fmadd_ps(a,_mm512_load_ps(x+16*(j+i)),sums[i]);
                sums[i+1]=_mm512_fmadd_ps(b,_mm512_load_ps(x+16*(j+i+1)),sums[i+1]);
            }
        }
    }
    if constexpr(!weights_only){
#pragma GCC unroll 8
        for(uint i=0;i<8;i++)sums[i]=_mm512_add_ps(sums[i],sums[i+8]);
#pragma GCC unroll 4
        for(uint i=0;i<4;i++)sums[i]=_mm512_add_ps(sums[i],sums[i+4]);
        auto lo=_mm512_add_ps(sums[0],sums[1]),hi=_mm512_add_ps(sums[2],sums[3]);
        _mm512_store_ps(dst,_mm512_add_ps(lo,hi));
    }
}

#include "paired_positions.hpp"

template<uint N,uint K,bool weights_only>
static void position_trial(const float* x,const unsigned short* w,float* y){
    constexpr uint stride=promptStride/4;
    static_assert(K%16==0 && N%16==0 && K<=MAX_INPUT && N<=MAX_OUTPUT);
    const auto begin=position_tick();
    if constexpr(!weights_only){
        if constexpr(PAIR_POSITIONS){
            // One pair per task. Scale indices to reach the team dispatch threshold.
            parallel_rows<256>([&](uint i){
                if(i%16==0){
                    const uint t=(i/16)*2;
                    pack_pair<K>(x+t*stride,packed_input+t*K);
                }
            });
        }else parallel_rows<K>([&](uint j){
            if(j%16)return;
            for(uint t=0;t<32;t+=4)for(uint k=j;k<j+16;k+=4)
                transpose4<stride,16>(x+t*stride+k,packed_input+(t/16)*K*16+16*k+t%16);
        });
    }
    const auto mid=position_tick();
    if constexpr(PAIR_POSITIONS)paired_compute<N,K,weights_only>(w);
    else parallel_rows<N>([&](uint r){
        for(uint t=0;t<32;t+=16)
            position_row<K,weights_only>(packed_input+t*K,w+size_t(r)*K,packed_output+32*r+t);
    });
    const auto end=position_tick();
    if constexpr(!weights_only){
        parallel_rows<N>([&](uint r){
            if(r%16)return;
            for(uint t=0;t<32;t+=4)for(uint i=r;i<r+16;i+=4)
                transpose4<32,stride>(packed_output+i*32+t,y+t*stride+i);
        });
    }
    if constexpr(!PROFILE_POSITIONS)return;
    position_stats[0]++;
    position_stats[1]+=mid-begin;
    position_stats[2]+=end-mid;
    position_stats[3]+=position_tick()-end;
    position_stats[4]+=size_t(N)*K;
    position_stats[5]+=size_t(N)*32;
}
