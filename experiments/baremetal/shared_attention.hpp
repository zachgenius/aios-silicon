#pragma once
#ifdef AIOS_ROW_NORM
#include "row_norm.hpp"
#endif
// The compiler emits one owner per head after publishing the whole tile's
// KV writes. Stride is in floats. No prefix is inferred from tile width.
#ifndef AIOS_ZMM
#error "shared attention requires AVX-512F"
#endif

template<uint D,uint Stride,uint Group,uint blocks>
__attribute__((target("avx512f"),always_inline))
static inline void score_block(const float* q,const float* k,float* scores,uint t){
    __m512 acc[Group][blocks]={};
    for(uint d=0;d<D;d++){
        __m512 keys[blocks];
#pragma GCC unroll 4
        for(uint b=0;b<blocks;b++){
            keys[b]=_mm512_loadu_ps(k+(t+b*16)*D+d*16);
            asm("" : "+v"(keys[b]));
        }
#pragma GCC unroll 8
        for(uint a=0;a<Group;a++){
            auto x=_mm512_set1_ps(q[a*Stride+d]);
#pragma GCC unroll 4
            for(uint b=0;b<blocks;b++)
                acc[a][b]=_mm512_add_ps(acc[a][b],_mm512_mul_ps(x,keys[b]));
        }
    }
    for(uint a=0;a<Group;a++)for(uint b=0;b<blocks;b++)
        _mm512_storeu_ps(scores+a*Stride+t+b*16,acc[a][b]);
}

template<uint D,uint C,uint Stride,uint Group,uint Span=0>
__attribute__((target("avx512f"),noinline))
static void shared_scores(const float* q,const float* k,float* scores,
                          const long* cursor,uint active){
    static_assert(Group==1 || Group==2 || Group==4 || Group==8);
    // Complete a common range of keys across the tile before advancing.
    // Only the per-query suffix uses a lane-specific mask.
    if constexpr(Span){
        static_assert(Group==4 && Span%64==0);
        if(active==32 && cursor[0]>=1024){
            uint common=C;
            for(uint i=0;i<active;i++){
                uint live=uint(cursor[i*Stride/2])+1;
                if(live<common)common=live;
            }
            uint t=0;
            for(;t+Span<=common;t+=Span)
                for(uint i=0;i<32;i+=Group)
                    for(uint j=t;j<t+Span;j+=64)
                        score_block<D,Stride,Group,4>(q+i*Stride,k,scores+i*Stride,j);
            for(uint i=0;i<32;i++){
                uint live=uint(cursor[i*Stride/2])+1;
                if(live>t)key_scores<D,C,true>(q+i*Stride,k+t*D,scores+i*Stride+t,live-t);
            }
            return;
        }
    }
    uint i=0;
    if constexpr(Group>1){
        for(;i+Group<=active;i+=Group){
            uint live[Group],common=C;
            for(uint a=0;a<Group;a++){
                live[a]=uint(cursor[(i+a)*Stride/2])+1;
                if(live[a]<common)common=live[a];
            }
            constexpr uint blocks=Group>4?2:4;
            uint t=0;
            for(;t+blocks*16<=common;t+=blocks*16)
                score_block<D,Stride,Group,blocks>(q+i*Stride,k,scores+i*Stride,t);
            // t is block aligned. Each lane handles only its remaining live keys.
            for(uint a=0;a<Group;a++)if(t<live[a])
                key_scores<D,C,true>(q+(i+a)*Stride,k+t*D,scores+(i+a)*Stride+t,live[a]-t);
        }
    }
    for(;i<active;i++)
        key_scores<D,C,true>(q+i*Stride,k,scores+i*Stride,uint(cursor[i*Stride/2])+1);
}

template<uint D,uint Stride,uint Group>
__attribute__((target("avx512f"),always_inline))
static inline void value_range(const float* scores,const float* values,
                               __m512 (&acc)[Group][D/16],uint begin,uint end){
    constexpr uint vectors=D/16;
    for(uint t=begin;t<end;t++){
        __m512 probs[Group];
#pragma GCC unroll 8
        for(uint a=0;a<Group;a++)probs[a]=_mm512_set1_ps(scores[a*Stride+t]);
#pragma GCC unroll 16
        for(uint d=0;d<vectors;d++){
            auto v=_mm512_loadu_ps(values+t*D+16*d);
            asm("" : "+v"(v));
#pragma GCC unroll 8
            for(uint a=0;a<Group;a++)
                acc[a][d]=_mm512_add_ps(acc[a][d],_mm512_mul_ps(probs[a],v));
        }
    }
}

template<uint D,uint C,uint Stride,uint Group,uint Span=0>
__attribute__((target("avx512f"),noinline))
static void shared_values(float* scores,const float* values,float* dst,
                          const long* cursor,uint active,float scale){
    static_assert(D%16==0 && D<=256 && Group>=1 && Group<=8);
    constexpr uint vectors=D/16;
#ifndef AIOS_ROW_NORM
    static_assert(!Span,"tiled values require four-row normalization");
#endif
#ifdef AIOS_ROW_NORM
    // The compiler groups two or four queries for values. Normalize the
    // full quartet before its first value group, leaving any tail untouched.
    static_assert(Group==1 || Group==2 || Group==4);
    constexpr uint width=4;
    const uint batch=active/width*width;
    if constexpr(Span){
        static_assert(((Group==2 && D==128) || (Group==4 && D==64)) && Span%16==0);
        if(active==32 && cursor[0]>=1024){
            uint live[32],common=C;
            for(uint i=0;i<32;i++){
                live[i]=uint(cursor[i*Stride/2])+1;
                if(live[i]<common)common=live[i];
            }
            for(uint i=0;i<32;i+=width)
                row_norm<C,Stride,width,true,true>(scores+i*Stride,live+i,scale);
            // Save the running FP32 sums in their final slots between ranges.
            // Never form a second partial sum or change the reduction order.
            for(uint t=0;t<common;t+=Span){
                uint end=t+Span<common?t+Span:common;
                for(uint i=0;i<32;i+=Group){
                    __m512 acc[Group][vectors]={};
                    if(t)for(uint a=0;a<Group;a++)for(uint d=0;d<vectors;d++)
                        acc[a][d]=_mm512_loadu_ps(dst+(i+a)*Stride+16*d);
                    value_range<D,Stride,Group>(scores+i*Stride,values,acc,t,end);
                    for(uint a=0;a<Group;a++)for(uint d=0;d<vectors;d++)
                        _mm512_storeu_ps(dst+(i+a)*Stride+16*d,acc[a][d]);
                }
            }
            for(uint i=0;i<32;i++)if(live[i]>common){
                __m512 acc[1][vectors];
                for(uint d=0;d<vectors;d++)acc[0][d]=_mm512_loadu_ps(dst+i*Stride+16*d);
                value_range<D,Stride,1>(scores+i*Stride,values,acc,common,live[i]);
                for(uint d=0;d<vectors;d++)_mm512_storeu_ps(dst+i*Stride+16*d,acc[0][d]);
            }
            return;
        }
    }
#endif
    uint i=0;
    if constexpr(Group>1){
        for(;i+Group<=active;i+=Group){
            uint live[Group],common=C;
            for(uint a=0;a<Group;a++){
                live[a]=uint(cursor[(i+a)*Stride/2])+1;
                if(live[a]<common)common=live[a];
#ifdef AIOS_ROW_NORM
                if(i>=batch)
#endif
                normalized_values<D,C,true>(scores+(i+a)*Stride,values,dst+(i+a)*Stride,live[a],scale);
            }
#ifdef AIOS_ROW_NORM
            if(i<batch && i%width==0){
                uint lengths[width];
                for(uint n=0;n<width;n++)lengths[n]=uint(cursor[(i+n)*Stride/2])+1;
                row_norm<C,Stride,width,true,true>(scores+i*Stride,lengths,scale);
            }
#endif
            __m512 acc[Group][vectors]={};
            value_range<D,Stride,Group>(scores+i*Stride,values,acc,0,common);
#pragma GCC unroll 8
            for(uint a=0;a<Group;a++){
                for(uint t=common;t<live[a];t++){
                    auto p=_mm512_set1_ps(scores[(i+a)*Stride+t]);
                    for(uint d=0;d<vectors;d++)
                        acc[a][d]=_mm512_add_ps(acc[a][d],_mm512_mul_ps(p,_mm512_loadu_ps(values+t*D+16*d)));
                }
                for(uint d=0;d<vectors;d++)_mm512_storeu_ps(dst+(i+a)*Stride+16*d,acc[a][d]);
            }
        }
    }
    for(;i<active;i++)
        normalized_values<D,C>(scores+i*Stride,values,dst+i*Stride,uint(cursor[i*Stride/2])+1,scale);
}
