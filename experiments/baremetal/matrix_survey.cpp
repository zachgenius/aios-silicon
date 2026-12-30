// Linux-only calibration on the original BF16 matrices with synthetic inputs.
// Warm the control once and retain every output row for bitwise comparison.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <thread>
#include <vector>
#include "team.hpp"
#include "x86.hpp"
using uint=unsigned;
extern "C" [[noreturn]] void team_timeout(){std::abort();}
template<uint K,bool half>
float dot(const float* x,const unsigned short* w){return dot_body<K,half>(x,w);}
#include "survey_tile.hpp"

static constexpr unsigned variants=10;
using Fn=void (*)(uint,const unsigned char*,const unsigned char*,unsigned char*,NoBias);
struct Matrix {unsigned n,k,shape;size_t offset;Fn control;Fn trials[variants];};
template<uint N,uint K,uint R>
constexpr Matrix make(unsigned shape,size_t offset){
    return {N,K,shape,offset,project<N,K,false,R,4,NoBias>,{
#define GROUPS(r) project<N,K,false,r,1,NoBias>,project<N,K,false,r,2,NoBias>,\
    project<N,K,false,r,4,NoBias>,project<N,K,false,r,8,NoBias>,project<N,K,false,r,16,NoBias>
        GROUPS(3),GROUPS(4)
#undef GROUPS
    }};
}
static constexpr Matrix jobs[]={
#include "survey_jobs.inc"
};
int main(int argc,char**argv){
    if(argc!=2 || !__builtin_cpu_supports("avx512f"))return 1;
    auto f=std::fopen(argv[1],"rb");
    if(!f)return 2;
    std::fseek(f,0,SEEK_END);
    long length=std::ftell(f);
    std::rewind(f);
    std::vector<unsigned char> data(length);
    if(std::fread(data.data(),1,length,f)!=size_t(length))return 3;
    std::fclose(f);
    size_t bytes=0;
    for(auto& m:jobs){
        if(m.offset+size_t(m.n)*m.k*2>data.size() || m.shape>=numShapes ||
           m.n*4>promptStride || m.k*4>promptStride)return 4;
        bytes+=size_t(m.n)*32*4;
    }
    std::vector<unsigned char> gold(bytes),out(promptStride*32);
    std::vector<float> inputs(promptStride*8);
    for(size_t i=0;i<inputs.size();i++)inputs[i]=float(int((i*173+i/97)%353)-176)/37;
    team::team_init(4);
    std::thread workers[3];
    for(unsigned i=1;i<4;i++){
        workers[i-1]=std::thread(team::team_worker,i);
        team::team_ready(i);
    }
    for(int rep=-1;rep<5;rep++)for(unsigned s=0;s<(rep<0?1:variants);s++){
        unsigned index=(s+3*(rep+1))%variants;
        long long ns[numShapes]={};
        size_t offset=0;
        for(auto& m:jobs){
            auto fn=rep<0?m.control:m.trials[index];
            auto start=std::chrono::steady_clock::now();
            fn(32,(const unsigned char*)inputs.data(),data.data()+m.offset,out.data(),NoBias{});
            ns[m.shape]+=std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now()-start).count();
            for(unsigned i=0;i<32;i++,offset+=m.n*4){
                auto row=out.data()+i*promptStride;
                if(rep<0)std::memcpy(gold.data()+offset,row,m.n*4);
                else if(std::memcmp(gold.data()+offset,row,m.n*4))std::abort();
            }
        }
        if(rep>=0){
            std::printf("%u",index);
            for(auto n:ns)std::printf(" %lld",n);
            std::puts("");
        }
    }
    team::team_finish();
    for(auto& t:workers)t.join();
}
