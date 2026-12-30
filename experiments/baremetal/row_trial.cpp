// Linux diagnostic only. The Python driver supplies the guest exponential.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
using uint=unsigned;
#include "x86.hpp"
// GUEST_EXP
#include "attention.hpp"
#include "row_norm.hpp"

constexpr uint C=2048;
template<uint S,uint D>
void trial(){
    using Clock=std::chrono::steady_clock;
    static float original[32*S],x[32*S],gold[32*S];
    uint live[32];
    constexpr uint modes=7;
    auto run=[&](uint mode,float* data,float scale){
        if(!mode){
            for(uint i=0;i<32;i++)
                normalized_values<D,C,true>(data+i*S,nullptr,nullptr,live[i],scale);
        }else{
            const uint n=mode==1 || mode==5?1:mode==2?2:4;
            for(uint i=0;i<32;i+=n){
                if(mode==1)row_norm<C,S,1>(data+i*S,live+i,scale);
                if(mode==2)row_norm<C,S,2>(data+i*S,live+i,scale);
                if(mode==3)row_norm<C,S,4>(data+i*S,live+i,scale);
                if(mode==4)row_norm<C,S,4,true>(data+i*S,live+i,scale);
                if(mode==5)row_norm<C,S,1,false,true>(data+i*S,live+i,scale);
                if(mode==6)row_norm<C,S,4,true,true>(data+i*S,live+i,scale);
            }
        }
    };
    auto reset=[&](float* dst){
        for(uint i=0;i<32;i++)std::memcpy(dst+i*S,original+i*S,(C+1)*sizeof(float));
    };
    auto compare=[&](uint m){
        for(uint i=0;i<32;i++)if(std::memcmp(x+i*S,gold+i*S,(C+1)*sizeof(float))){
            for(uint j=0;j<=C;j++)if(std::memcmp(x+i*S+j,gold+i*S+j,4)){
                std::fprintf(stderr,"mode %u depth %u live %u j %u got %a expected %a\n",
                             m,D,live[i],j,x[i*S+j],gold[i*S+j]);
                std::abort();
            }
        }
    };
    for(uint test=0;test<8;test++)for(uint base=0;base<C;base+=32){
        for(uint i=0;i<32;i++){
            live[i]=base+(i*13)%32+1;
            for(uint j=0;j<=C;j++){
                float v=float(int((i*137+j*29)%997)-498)/23;
                if(test==1)v=-__FLT_MAX__;
                if(test==2)v=j?-87.f+(int(j%7)-3)*.00001f:0;
                if(test==3)v=-float(j)*.34657359f;
                if(test==4 && i%3==0 && j==live[i]/2)v=__builtin_nanf("");
                if(test==5 && i%5==0 && j==live[i]-1)v=__builtin_inff();
                if(test==6)v=-__builtin_inff();
                if(test==7)v=j%2?0.f:-0.f;
                original[i*S+j]=j<live[i]?v:__builtin_nanf("123");
            }
        }
        for(uint m=0;m<modes;m++){
            auto data=m?x:gold;
            reset(data);
            run(m,data,test?1.f:.125f);
            if(m)compare(m);
        }
    }
    for(uint i=0;i<32;i++)for(uint j=0;j<=C;j++)
        original[i*S+j]=float(int((i*137+j*29)%997)-498)/23;
    // Move each variant through every slot twice. Time only the kernel.
    for(uint r=0;r<2*modes;r++){
        for(uint j=0;j<modes;j++){
            uint m=(r+j)%modes;
            long long ns=0;
            for(uint base=0;base<C;base+=32){
                for(uint i=0;i<32;i++)live[i]=base+i+1;
                reset(x);
                auto start=Clock::now();
                run(m,x,D==128?.08838835f:.125f);
                asm volatile("":::"memory");
                ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
                reset(gold);
                run(0,gold,D==128?.08838835f:.125f);
                compare(m);
            }
            std::printf("%u %u %u %lld\n",D,r,m,ns);
        }
    }
}

__attribute__((target("avx512f")))
static void check_exp(){
    // Dense sweep over the active exponential range plus both clamp sides.
    for(uint i=0;i<2097152;i+=8){
        float input[8],a[8],b[8];
        for(uint j=0;j<8;j++)input[j]=-float(i+j)*(88.f/2097152);
        auto v=_mm256_loadu_ps(input);
        _mm256_storeu_ps(a,exp_negative(v));
        _mm256_storeu_ps(b,row_exp(v));
        if(std::memcmp(a,b,sizeof a))std::abort();
    }
}

int main(){
    check_exp();
    trial<186624/4,128>();
    trial<287488/4,64>();
}
