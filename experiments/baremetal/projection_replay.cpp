// Linux-only diagnostic. Replay projection shapes independently of decoder dependencies.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include <cstdint>
#include "team.hpp"
#include "x86.hpp"

extern "C" [[noreturn]] void team_timeout(){std::abort();}
struct Matrix {unsigned n,k; size_t offset;};
static constexpr Matrix jobs[]={
#include "spans.inc"
};
enum Mode {Empty,Load,Widen,Hot,HotFloat,Normal,SingleDispatch,Group,Striped,Modes};
static constexpr const char* labels[]={"empty","load","widen","hot","hot_fp32","normal",
                                       "single_dispatch","group4","striped4"};
alignas(64) static float x[4096],hot[8192];
static const unsigned short *original,*striped;

static inline __m256 expand(const unsigned short* w){
    auto v=_mm_loadu_si128(reinterpret_cast<const __m128i*>(w));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(v),16));
}
static inline float reduce(__m256 a,__m256 b){
    auto p=_mm256_add_ps(a,b);
    auto t=_mm_add_ps(_mm256_castps256_ps128(p),_mm256_extractf128_ps(p,1));
    t=_mm_add_ps(t,_mm_shuffle_ps(t,t,0xb1));
    return _mm_cvtss_f32(_mm_add_ss(t,_mm_movehl_ps(t,t)));
}

template<Mode mode,unsigned K>
static void rows(const Matrix& m,float* out,unsigned id,unsigned threads){
    auto weights=(mode==Striped?striped:original)+m.offset;
    constexpr unsigned group=(mode==Group || mode==Striped)?4:1;
    unsigned first=(m.n/group)*id/threads,last=(m.n/group)*(id+1)/threads;
    for(unsigned r=first;r<last;r++){
        auto w=weights+size_t(r)*group*K;
        if constexpr(mode==Load || mode==Widen){
            for(unsigned j=0;j<K;j+=16){
                if constexpr(mode==Load){
                    auto v=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w+j));
                    asm volatile(""::"x"(v));
                }else{
                    auto a=expand(w+j),b=expand(w+j+8);
                    asm volatile(""::"x"(a),"x"(b));
                }
            }
        }else if constexpr(mode==HotFloat){
            __m256 a={},b={};
            for(unsigned j=0;j<K;j+=16){
                auto v=hot+(r%2)*K+j;
                a=_mm256_fmadd_ps(_mm256_load_ps(v),_mm256_load_ps(x+j),a);
                b=_mm256_fmadd_ps(_mm256_load_ps(v+8),_mm256_load_ps(x+j+8),b);
            }
            out[r]=reduce(a,b);
        }else if constexpr(group==4){
            __m256 a[4]={},b[4]={};
            for(unsigned j=0;j<K;j+=16){
                auto l=_mm256_load_ps(x+j),h=_mm256_load_ps(x+j+8);
                for(unsigned t=0;t<4;t++){
                    auto v=w+(mode==Striped?4*j+16*t:t*K+j);
                    a[t]=_mm256_fmadd_ps(expand(v),l,a[t]);
                    b[t]=_mm256_fmadd_ps(expand(v+8),h,b[t]);
                }
            }
            for(unsigned t=0;t<4;t++)out[4*r+t]=reduce(a[t],b[t]);
        }else{
            out[r]=dot_body<K,false>(x,mode==Hot?original+(r%2)*K:w);
        }
    }
}
struct Work{const Matrix* m;float* dst;};
template<Mode mode> static void job(const void* ptr,unsigned id,unsigned n){
    auto w=static_cast<const Work*>(ptr);
    if constexpr(mode==Empty){asm volatile("":::"memory");return;}
    switch(w->m->k){
        case 1024:rows<mode,1024>(*w->m,w->dst,id,n);break;
        case 2048:rows<mode,2048>(*w->m,w->dst,id,n);break;
        case 3072:rows<mode,3072>(*w->m,w->dst,id,n);break;
        default:std::abort();
    }
}
static void run(Mode mode,float* out){
    static team::Task table[]={job<Empty>,job<Load>,job<Widen>,job<Hot>,job<HotFloat>,
                               job<Normal>,nullptr,job<Group>,job<Striped>};
    if(mode==SingleDispatch){
        team::dispatch([](const void* src,unsigned id,unsigned n){
            auto p=*static_cast<float* const*>(src);
            for(auto& m:jobs){Work w{&m,p};job<Normal>(&w,id,n);p+=m.n;}
        },&out);
    }else{
        for(auto& m:jobs){
            Work w{&m,out};
            team::dispatch(table[mode],&w);
            out+=m.n;
        }
    }
}
int main(int argc,char** argv){
    if(argc!=3)return 1;
    unsigned threads=std::atoi(argv[2]);
    size_t length=0,count=0;
    for(auto& m:jobs){
        length=std::max(length,m.offset+size_t(m.n)*m.k);
        count+=m.n;
    }
    std::vector<unsigned short> data(length),packed(length);
    std::vector<float> output(count),ref(count);
    auto f=std::fopen(argv[1],"rb");
    if(!f || std::fread(data.data(),2,length,f)!=length)return 2;
    std::fclose(f);
    for(auto& m:jobs)for(unsigned r=0;r<m.n;r+=4)for(unsigned j=0;j<m.k;j+=16)
        for(unsigned t=0;t<4;t++)
            std::memcpy(&packed[m.offset+r*m.k+4*j+16*t],&data[m.offset+(r+t)*m.k+j],32);
    original=data.data();striped=packed.data();
    for(int i=0;i<4096;i++)x[i]=float(i%17-8)/32;
    for(int i=0;i<8192;i+=8)_mm256_store_ps(hot+i,expand(original+i));
    std::thread workers[7];
    team::team_init(threads);
    for(unsigned i=1;i<threads;i++){
        workers[i-1]=std::thread(team::team_worker,i);
        team::team_ready(i);
    }
    run(Normal,ref.data());
    for(int round=-1;round<Modes;round++)for(int i=0;i<Modes;i++){
        auto mode=Mode((i+round+Modes)%Modes);
        std::memset(output.data(),0xff,count*sizeof(float));
        auto start=std::chrono::steady_clock::now();
        run(mode,output.data());
        auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start);
        if(mode>=Normal && std::memcmp(output.data(),ref.data(),count*sizeof(float)))std::abort();
        if(round>=0)std::printf("%s %lld\n",labels[mode],(long long)ns.count());
    }
    team::team_finish();
    for(auto& t:workers)if(t.joinable())t.join();
}
