// Linux diagnostic only. Use a single real matrix of each shape and the
// emitted lane stride. Time full tiles, including any runtime packing.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include "team.hpp"
#include "x86.hpp"
using uint=unsigned;
extern "C" [[noreturn]] void team_timeout(){std::abort();}
template<uint K,bool half>
float dot(const float* x,const unsigned short* w){return dot_body<K,half>(x,w);}
constexpr size_t promptStride=STRIDE;
#include "tile.hpp"
constexpr size_t stride=promptStride/4;
using word=unsigned short;
using Clock=std::chrono::steady_clock;

enum Mode {stock,linear,striped,expanded,compact,both,no_fold,unrolled,ahead,later,streamed,stripe_ahead,stripe_later,last_mode};
template<Mode M> constexpr bool pack_input=M==compact || M==both;
template<Mode M> constexpr bool pack_weight=M==striped || M==both || M==stripe_ahead || M==stripe_later;
template<Mode M,uint K,uint L>
__attribute__((noinline))
static void block(const float* x,const word* w,float* y,const word* next){
    __m512 a[L]={},b[L]={},c[L]={},d[L]={};
    constexpr uint step=M==unrolled?32:16;
    for(uint base=0;base<K;base+=step){
#pragma GCC unroll 2
        for(uint j=base;j<base+step;j+=16){
            if constexpr(L==6 && M>unrolled){
                constexpr int locality=M==streamed?3:2;
                __builtin_prefetch(next+2*j,0,locality);
            }
            auto read=[&](uint r){
                if constexpr(M==expanded)
                    return _mm512_loadu_ps(reinterpret_cast<const float*>(w)+K*r+j);
                auto p=w+(pack_weight<M>?4*j+r*16:r*K+j);
                auto u=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
                return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(u),16));
            };
            auto p=read(0),q=read(1),r=read(2),s=read(3);
#pragma GCC unroll 6
            for(uint i=0;i<L;i++){
                auto v=_mm512_loadu_ps(x+(pack_input<M>?j*L+16*i:i*stride+j));
                asm("" : "+v"(v));
                a[i]=_mm512_fmadd_ps(p,v,a[i]); b[i]=_mm512_fmadd_ps(q,v,b[i]);
                c[i]=_mm512_fmadd_ps(r,v,c[i]); d[i]=_mm512_fmadd_ps(s,v,d[i]);
            }
        }
    }
#pragma GCC unroll 6
    for(uint i=0;i<L;i++){
        if constexpr(M==no_fold){
            asm volatile(""::"v"(a[i]),"v"(b[i]),"v"(c[i]),"v"(d[i]));
        }else{
#pragma GCC unroll 4
            for(uint r=0;r<4;r++){
                auto z=r==3?d[i]:r==2?c[i]:r?b[i]:a[i];
                auto pair=_mm256_add_ps(_mm512_castps512_ps256(z),
                    _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(z),1)));
                auto v=_mm_add_ps(_mm256_castps256_ps128(pair),_mm256_extractf128_ps(pair,1));
                auto s=_mm_add_ps(v,_mm_shuffle_ps(v,v,0xb1));
                y[i*stride+r]=_mm_cvtss_f32(_mm_add_ss(s,_mm_movehl_ps(s,s)));
            }
        }
    }
}
template<Mode M,uint N,uint K,uint Panel>
void measure(const float* x,const word* w,float* y,float* work){
    if constexpr(M==stock){
        project<N,K,false,4,Panel>(32,(const unsigned char*)x,(const unsigned char*)w,
                                    (unsigned char*)y,NoBias{});
        return;
    }
    if constexpr(pack_input<M>){
        parallel_rows<K/16*32>([&](uint v){
            uint t=v/(K/16),j=v%(K/16)*16;
            uint size=t<24?6:4,first=t/size*size;
            _mm512_storeu_ps(work+first*K+j*size+(t-first)*16,_mm512_loadu_ps(x+t*stride+j));
        });
    }
    attention_heads<N/(4*Panel)>([&](uint g){
        auto tile=[&]<uint L>(uint t){
            for(uint row=g*4*Panel;row<(g+1)*4*Panel;row+=4){
                constexpr uint distance=(M==later || M==stripe_later)?8*Panel:4*Panel;
                uint next=row+distance<N?row+distance:row;
                block<M,K,L>(pack_input<M>?work+t*K:x+t*stride,
                    w+row*K*(M==expanded?2:1),y+t*stride+row,w+size_t(next)*K+((t/6)%2)*2*K);
            }
        };
        for(uint t=0;t<24;t+=6)tile.template operator()<6>(t);
        tile.template operator()<4>(24);
        tile.template operator()<4>(28);
    });
}

#ifndef STREAM
constexpr int count=unrolled+1;
template<class T> T* aligned(std::vector<T>& a){
    return a.data()+((64-size_t(a.data())%64)%64)/sizeof(T);
}
template<uint N,uint K,uint Panel>
void trial(FILE* file,size_t offset){
    static_assert(N%(4*Panel)==0 && K%32==0 && stride>=N && stride>=K);
    constexpr size_t words=size_t(N)*K;
    std::vector<word> buf(4*words+32);
    auto w=aligned(buf),packed=w+words,wide=w+2*words;
    if(std::fseek(file,offset,SEEK_SET) || std::fread(w,2,words,file)!=words)std::abort();
    for(size_t i=0;i<words;i++){
        size_t row=i/K,j=i%K;
        packed[row/4*4*K+j/16*64+row%4*16+j%16]=w[i];
        reinterpret_cast<float*>(wide)[i]=__builtin_bit_cast(float,uint(w[i])<<16);
    }
    std::vector<float> input(stride*32+16),work(32*K+16),gold(stride*32+16),output(gold.size());
    auto x=aligned(input),tmp=aligned(work),y=aligned(output),ref=aligned(gold);
    for(uint i=0;i<stride*32;i++)x[i]=float(int((i*173+i/97)%353)-176)/37;
#define RUN(m) measure<m,N,K,Panel>
    decltype(&RUN(stock)) variants[]={RUN(stock),RUN(linear),RUN(striped),RUN(expanded),
                                      RUN(compact),RUN(both),RUN(no_fold),RUN(unrolled)};
#undef RUN
    variants[stock](x,w,ref,tmp);
    constexpr int steps=words<2000000?12:4;
    for(int rep=0;rep<count;rep++)for(int j=0;j<count;j++){
        int m=(j+rep*3)%count;
        auto weights=m==expanded?wide:m==striped || m==both?packed:w;
        std::fill(y,y+stride*32,0.f);
        variants[m](x,weights,y,tmp);
        if(m!=no_fold && std::memcmp(ref,y,stride*32*4))std::abort();
        auto start=Clock::now();
        for(int i=0;i<steps;i++)variants[m](x,weights,y,tmp);
        auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
        if(m!=no_fold && std::memcmp(ref,y,stride*32*4))std::abort();
        std::printf("%u %u %d %d %lld\n",N,K,rep,m,(long long)(ns/steps));
    }
}
#else
using Fn=void (*)(const float*,const word*,float*,float*);
struct Job { uint n,k,id; size_t offset; Fn f[8]; };
#ifdef LOOKAHEAD
// Replay E725's existing weight order. Vary row grouping separately
// from prefetch distance without widening or repacking any weight.
template<uint N,uint K,bool S,uint P,uint D,uint Local>
static void sweep(const float* x,const word* w,float* y,float*){
    static_assert(N%(4*P)==0);
    parallel_rows<N>([&](uint first){
        if(first%(4*P))return;
        auto visit=[&]<uint L>(uint t){
            for(uint r=first;r<first+4*P;r+=4){
                constexpr uint offset=4*P*D;
                uint future=r+offset<N?r+offset:r;
                matrix_block<K,false,L,4,NoBias,S,Local>(x+t*stride,w+size_t(r)*K,
                    y+t*stride+r,{},r,w+size_t(future)*K+((t/6)%2)*2*K);
            }
        };
        for(uint t=0;t<24;t+=6)visit.template operator()<6>(t);
        visit.template operator()<4>(24);
        visit.template operator()<4>(28);
    });
}

template<uint N,uint K,bool S,uint D>
constexpr Job job(uint id,size_t offset){
    constexpr uint P=N<3072 || K>2048?2:4;
    constexpr uint L=S?2:3;
    return {N,K,id,offset,{sweep<N,K,S,P,D,L>,sweep<N,K,S,1,1,L>,sweep<N,K,S,1,2,L>,
                           sweep<N,K,S,2,1,L>,sweep<N,K,S,2,2,L>,sweep<N,K,S,4,1,L>,
                           sweep<N,K,S,8,1,L>,sweep<N,K,S,P,D,5-L>}};
}
#else
template<uint N,uint K,uint P>
constexpr Job job(uint id,size_t offset){
#define RUN(m) measure<m,N,K,P>
    return {N,K,id,offset,{RUN(stock),RUN(linear),RUN(ahead),RUN(later),RUN(streamed),
                           RUN(striped),RUN(stripe_ahead),RUN(stripe_later)}};
#undef RUN
}
#endif
constexpr Job jobs[]={
#include "shapes.inc"
};
static void stream(FILE* f){
    std::fseek(f,0,SEEK_END);
    long bytes=std::ftell(f);
    std::rewind(f);
    if(bytes<=0 || bytes%2)std::abort();
    std::vector<word> raw(bytes/2+32);
    auto w=raw.data()+((64-size_t(raw.data())%64)%64)/2;
    if(std::fread(w,1,bytes,f)!=size_t(bytes))std::abort();
    std::vector<float> tmp(stride*32+16),input(tmp.size()),output(tmp.size());
    auto x=input.data()+((64-size_t(input.data())%64)%64)/4;
    auto y=output.data()+((64-size_t(output.data())%64)%64)/4;
    for(uint i=0;i<stride*32;i++)x[i]=float(int((i*173+i/97)%353)-176)/37;
    size_t size=0;
    for(auto& m:jobs)size+=m.n*32;
    std::vector<float> ref(size);
#ifdef LOOKAHEAD
    auto alt=w;
    for(auto& m:jobs)if(m.offset+size_t(m.n)*m.k>size_t(bytes)/2)std::abort();
#else
    // Repack all matrices once, outside timing. Compare to a full, saved
    // row-major pass. Keep both banks live to rotate the execution order.
    std::vector<word> other(raw.size());
    auto alt=other.data()+((64-size_t(other.data())%64)%64)/2;
    for(auto& m:jobs){
        auto k=m.k;
        if(m.offset+size_t(m.n)*k>size_t(bytes)/2)std::abort();
        for(uint r=0;r<m.n;r++)for(uint j=0;j<k;j+=16)
            std::memcpy(alt+m.offset+(r/4)*4*k+j*4+(r%4)*16,w+m.offset+r*k+j,32);
    }
#endif
    for(int rep=-1;rep<8;rep++)for(int step=0;step<(rep<0?1:8);step++){
        uint mode=rep<0?0:(step+rep*3)%8;
        size_t cursor=0;
        long long ns[SHAPES]={};
        for(auto& m:jobs){
            auto weights=(mode>=5?alt:w)+m.offset;
            auto start=Clock::now();
            m.f[mode](x,weights,y,tmp.data());
            ns[m.id]+=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
            for(uint i=0;i<32;i++){
                if(rep<0)std::memcpy(ref.data()+cursor,y+i*stride,m.n*4);
                else if(std::memcmp(ref.data()+cursor,y+i*stride,m.n*4))std::abort();
                cursor+=m.n;
            }
        }
        if(rep>=0){
            std::printf("%u",mode);
            for(auto n:ns)std::printf(" %lld",n);
            std::puts("");
        }
    }
}
#endif
int main(int argc,char**argv){
    if(argc!=2 || !__builtin_cpu_supports("avx512f"))return 1;
    auto f=std::fopen(argv[1],"rb");
    if(!f)return 2;
    team::team_init(4);
    std::thread workers[3];
    for(uint i=1;i<4;i++){
        workers[i-1]=std::thread(team::team_worker,i);
        team::team_ready(i);
    }
#ifdef STREAM
    stream(f);
#else
#include "shapes.inc"
#endif
    team::team_finish();
    for(auto& t:workers)t.join();
    std::fclose(f);
}
