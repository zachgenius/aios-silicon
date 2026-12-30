// Freestanding CPU image. No platform headers, runtime, allocator or system calls.
using uint=unsigned;
using size_t=__SIZE_TYPE__;
struct IO {size_t off,n;};
#define INFINITY __builtin_inff()
inline float max(float a,float b){return a>b?a:b;}
inline void bad(uint* e){*e=1;}
inline float sqrt(float x){
#if defined(__x86_64__)
    return __builtin_sqrtf(x);
#else
    float y;
    asm("fsqrt %s0, %s1":"=w"(y):"w"(x));
    return y;
#endif
}
// The captured position range is 0..8191. Reduce in double before polynomial evaluation.
static float wave(float v,bool cosine){
    double x=v;
    int k=int(x*0.63661977236758134+(x<0?-0.5:0.5));
    double z=x-k*1.57079632679489662,t=z*z;
    double s=z*(1+t*(-1./6+t*(1./120+t*(-1./5040+t*(1./362880-t/39916800)))));
    double c=1+t*(-1./2+t*(1./24+t*(-1./720+t*(1./40320-t/3628800))));
    uint q=(uint(k)+cosine)&3;
    double y=(q&1)?c:s;
    return float((q&2)?-y:y);
}
inline float cos(float v){return wave(v,true);}
inline float sin(float v){return wave(v,false);}
inline float exp(float v){
    if(v < -87.f)return 0;
    if(v > 88.72f)return INFINITY;
    if(!__builtin_isfinite(v))return v;
    double x=v;
    int k=int(x*1.4426950408889634+(x<0?-0.5:0.5));
    double r=x-k*0.69314718055994531;
    double e=1+r*(1+r*(1./2+r*(1./6+r*(1./24+r*(1./120+r*(1./720+r*(1./5040+r/40320)))))));
    return float(e*__builtin_bit_cast(double,((unsigned long)(1023+k)<<52)));
}

#if defined(__x86_64__)
#include "../baremetal/x86.hpp"
#else
struct Half {
    const unsigned short* p;
    float operator[](uint i) const {return float(__builtin_bit_cast(_Float16,p[i]));}
};

#endif

// GELU(x) = x Phi(x). Expand the integral about zero after factoring
// out the normal density. All terms of the remaining series are positive.
static inline float gelu(float x){
    if(x>=6.f)return x;
    if(x<=-6.f)return -0.f;
    double square=double(x)*x;
    double sum=1, term=1;
    for(uint j=1;j<=52;j++){
        term*=square/(2*j+1);
        sum+=term;
        if(term<sum*1e-14)break;
    }
    double density=0.39894228040143268*exp(float(-0.5*square));
    return float(x*(0.5+x*density*sum));
}

#if !defined(__x86_64__)
// Each generated width is a multiple of 16. Expand the original 16-bit weights,
// accumulate four independent vectors, then combine the results on the CPU.
template<uint N,bool fp16> static inline __attribute__((always_inline)) float dot_body(const float* x,const unsigned short* w){
    static_assert(N && N%16==0);
    uint n=N/16;
    float sum;
    asm volatile(
        "movi v0.4s,#0\n movi v1.4s,#0\n movi v2.4s,#0\n movi v3.4s,#0\n"
        "1: ldp q16,q17,[%[w]],#32\n ldp q4,q5,[%[x]],#32\n"
        ".if %c[half]\n"
        "fcvtl v18.4s,v16.4h\n fcvtl2 v19.4s,v16.8h\n"
        "ldp q6,q7,[%[x]],#32\n"
        "fcvtl v20.4s,v17.4h\n fcvtl2 v21.4s,v17.8h\n"
        ".else\n"
        "shll v18.4s,v16.4h,#16\n shll2 v19.4s,v16.8h,#16\n"
        "ldp q6,q7,[%[x]],#32\n"
        "shll v20.4s,v17.4h,#16\n shll2 v21.4s,v17.8h,#16\n"
        ".endif\n"
        "fmla v0.4s,v18.4s,v4.4s\n fmla v1.4s,v19.4s,v5.4s\n"
        "fmla v2.4s,v20.4s,v6.4s\n fmla v3.4s,v21.4s,v7.4s\n"
        "subs %w[n],%w[n],#1\n b.ne 1b\n"
        "fadd v0.4s,v0.4s,v1.4s\n fadd v2.4s,v2.4s,v3.4s\n"
        "fadd v0.4s,v0.4s,v2.4s\n faddp v0.4s,v0.4s,v0.4s\n faddp %s[y],v0.2s"
        :[x]"+&r"(x),[w]"+&r"(w),[n]"+&r"(n),[y]"=w"(sum):[half]"i"(int(fp16)):
        "cc","memory","v0","v1","v2","v3","v4","v5","v6","v7","v16","v17","v18","v19","v20","v21");
    return sum;
}
#endif
// Preserve the BF16 symbol signature in previously pinned static images.
// Even a changed symbol length affects the Mach-O header in the guest text.
template<uint N> static __attribute__((noinline)) float dot(const float* x,const unsigned short* w){
    return dot_body<N,false>(x,w);
}
template<uint N,bool fp16> static __attribute__((noinline)) float dot(const float* x,const unsigned short* w){
    return dot_body<N,fp16>(x,w);
}
#ifndef AIOS_KERNEL_TEST
#ifdef AIOS_TEAM
#include "../baremetal/team.hpp"
#endif
#define AIOS_MASK_EXTENT 1
#include "program.inc"
#include "request.h"
static_assert(contextLimit<=maxPrompt);
#ifdef AIOS_CANCEL
extern "C" int aios_cancel();
#endif
#ifdef AIOS_VERIFY4
#include "../baremetal/verify.hpp"
#if defined(AIOS_DRAFT_SCREEN) || defined(AIOS_DEFER_HEAD)
#include "../baremetal/draft.hpp"
#endif
#endif

#ifdef AIOS_CONTEXT_BENCH
static unsigned long long first_prediction;
extern "C" unsigned long long prediction_clock(){return first_prediction;}
#endif
static uint generate(Request& r,unsigned char* m){
#ifdef AIOS_CONTEXT_BENCH
    first_prediction=0;
#endif
#ifdef AIOS_VERIFY4
    verify4::stats={};
#endif
    constexpr uint vocab=outputs[0].n/4;
    if(!r.n || r.n>maxPrompt || !r.limit || r.limit>maxOutput ||
       r.n+r.limit-1>contextLimit || r.count)return 1;
    for(uint i=0;i<r.n;i++)if(r.ids[i]>=vocab)return 2;
    for(uint pos=0;pos<r.n+r.limit-1;pos++){
#ifdef AIOS_CANCEL
        if(aios_cancel()){r.count=0;return 5;}
#endif
#ifdef AIOS_VERIFY4
#if defined(AIOS_DRAFT_SCREEN) || defined(AIOS_DEFER_HEAD)
        if(pos>=r.n && r.limit-r.count>=4){
            uint status=self_draft::step(r,m,pos);
#else
        uint draft[3];
        if(pos>=r.n && r.limit-r.count>=4 && verify4::propose(r,draft)){
            uint status=verify4::step(r,m,pos,draft);
#endif
            if(status)return status;
            if(r.output[r.count-1]==r.eos)break;
            pos=r.n+r.count-2; // loop increment advances to the first uncommitted input
            continue;
        }
#endif
#ifdef AIOS_PROMPT_TILE
        if(pos+1<r.n){
            uint active=r.n-pos<promptWidth?r.n-pos:promptWidth;
#if defined(AIOS_PROMPT_PHASES) && !defined(AIOS_ZMM)
            // Smaller register files benefit from keeping eight inputs hot.
            if(active>8)active=8;
#endif
            for(uint t=0;t<active;t++){
                auto lane=m+t*promptStride;
                *reinterpret_cast<long*>(lane+inputs[0].off)=r.ids[pos+t];
                *reinterpret_cast<long*>(lane+inputs[1].off)=pos+t;
#ifndef AIOS_PREFIX
                float* mask=reinterpret_cast<float*>(lane+inputs[2].off);
                for(uint i=0;i<contextLimit;i++)mask[i]=i<=pos+t?0.f:-__FLT_MAX__;
#endif
            }
            pos+=active-1;
            uint error=0;
            prefill(m,&error,active,pos+1==r.n);
            if(error)return 3;
        }else{
#endif
            uint token=pos<r.n?r.ids[pos]:r.output[r.count-1];
            *reinterpret_cast<long*>(m+inputs[0].off)=token;
            *reinterpret_cast<long*>(m+inputs[1].off)=pos;
#ifndef AIOS_PREFIX
            float* mask=reinterpret_cast<float*>(m+inputs[2].off);
            for(uint i=0;i<inputs[2].n/sizeof(float);i++)mask[i]=i<=pos?0.f:-__FLT_MAX__;
#endif
            uint error=0;
#if defined(AIOS_FINAL_ONLY)
            evaluate(m,&error,pos+1>=r.n);
#else
            evaluate(m,&error);
#endif
            if(error)return 3;
#ifdef AIOS_PROMPT_TILE
        }
#endif
#ifdef AIOS_DECODE_PROBE
        decode_probe::steps++;
#endif
        if(pos+1<r.n)continue;
        auto scores=reinterpret_cast<float*>(m+outputs[0].off);
        uint best=0;
        for(uint i=0;i<vocab;i++){
            if(!__builtin_isfinite(scores[i]))return 4;
            if(scores[i]>scores[best])best=i;
        }
        r.output[r.count++]=best;
#ifdef AIOS_CONTEXT_BENCH
        if(r.count==1){
            unsigned a,d;
            asm volatile("lfence; rdtsc; lfence":"=a"(a),"=d"(d)::"memory");
            first_prediction=(static_cast<unsigned long long>(d)<<32)|a;
        }
#endif
        if(best==r.eos)break;
    }
    return 0;
}
#if defined(__x86_64__)
#include "layout.h"
#ifdef AIOS_BATCH4
#include "../baremetal/batch.hpp"
#endif
static_assert(sizeof(long)==8 && weightBytes<=scoreOffset &&
              outputs[0].off==scoreOffset && outputs[0].n==scoreBytes &&
              scoreOffset+scoreBytes<=dataBytes);
extern "C" void infer(Request* r,unsigned char* arenaPtr){
#ifdef AIOS_DECODE_PROBE
    if(r->n!=1){r->status=1;return;}
    decode_probe::begin();
#endif
#if defined(AIOS_DRAFT_SCREEN) || defined(AIOS_DEFER_HEAD)
    self_draft::begin();
#endif
    r->status=generate(*r,arenaPtr);
#if defined(AIOS_DRAFT_SCREEN) || defined(AIOS_DEFER_HEAD)
    self_draft::end();
#endif
#ifdef AIOS_DECODE_PROBE
    decode_probe::end();
#endif
}
#else
extern "C" __attribute__((noreturn)) void entry(Request* r,unsigned char* arenaPtr){
    r->status=generate(*r,arenaPtr);
    asm volatile("dsb sy\n hvc #0":::"memory");
    __builtin_unreachable();
}
#endif
#endif
