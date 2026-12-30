// Linux test harness. Linked only for differential tests and timing.
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cstring>
#include "request.h"
#include "layout.h"
#ifdef AIOS_CANCEL
extern "C" int aios_cancel(){return 0;}
#endif
#ifdef AIOS_VERIFY4
extern "C" void verify_report(unsigned*);
#endif
#ifdef AIOS_DRAFT_SCREEN
extern "C" int draft_init(unsigned,unsigned,unsigned);
extern "C" void draft_report(unsigned long long*);
#endif
extern "C" void infer(Request*,unsigned char*);
#ifdef AIOS_BATCH4
extern "C" void infer_batch(Request*,unsigned char*);
constexpr unsigned width=4;
#else
constexpr unsigned width=1;
constexpr size_t batchStride=0;
#endif
#ifdef AIOS_TEAM
#include <thread>
extern "C" void team_init(unsigned),team_worker(unsigned),team_ready(unsigned),team_finish();
extern "C" [[noreturn]] void team_timeout(){std::abort();}
struct Workers {
    std::thread threads[7];
    Workers(){
        const char* n=std::getenv("AIOS_THREADS");
        unsigned count=n?std::atoi(n):1;
        team_init(count);
        for(unsigned i=1;i<count;i++){
            threads[i-1]=std::thread(team_worker,i);
            team_ready(i);
        }
    }
    ~Workers(){
        team_finish();
        for(auto& t:threads)if(t.joinable())t.join();
    }
};
#endif
int main(int argc,char** argv){
#ifdef AIOS_ZMM
    if(!__builtin_cpu_supports("avx512f") || !__builtin_cpu_supports("avx2") ||
       !__builtin_cpu_supports("f16c") || !__builtin_cpu_supports("fma")){
        std::fprintf(stderr,"unsupported AVX-512F profile\n");
        return 6;
    }
#endif
#ifdef AIOS_DRAFT_SCREEN
    if(argc!=5 || draft_init(std::atoi(argv[2]),std::atoi(argv[3]),std::atoi(argv[4])))return 1;
#else
    if(argc!=2)return 1;
#endif
    auto arena=(unsigned char*)std::calloc(dataBytes,1);
    auto f=std::fopen(argv[1],"rb");
    if(!arena || !f || std::fread(arena,1,weightBytes,f)!=weightBytes || std::fgetc(f)!=EOF)return 2;
    std::fclose(f);
#ifdef AIOS_TEAM
    Workers workers;
#endif
    Request r[width];
    for(;;){
        auto n=std::fread(&r,1,sizeof r,stdin);
        if(!n && std::feof(stdin))break;
        if(n!=sizeof r)return 3;
        std::memset(arena+weightBytes,0,dataBytes-weightBytes);
        auto start=std::chrono::steady_clock::now();
#ifdef AIOS_BATCH4
        infer_batch(r,arena);
#else
        infer(r,arena);
#endif
        auto us=std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now()-start);
        std::fprintf(stderr,"%lld\n",(long long)us.count());
#ifdef AIOS_VERIFY4
        if(std::getenv("AIOS_VERIFY_STATS")){
            unsigned v[5];
            verify_report(v);
            std::fprintf(stderr,"VERIFY %u %u %u %u %u\n",v[0],v[1],v[2],v[3],v[4]);
        }
#endif
#ifdef AIOS_DRAFT_SCREEN
        unsigned long long v[4];
        draft_report(v);
        std::fprintf(stderr,"DRAFT %llu %llu %llu %llu\n",v[0],v[1],v[2],v[3]);
#endif
        for(unsigned i=0;i<width;i++){
            if(std::fwrite(r+i,1,sizeof(Request),stdout)!=sizeof(Request))return 4;
            if(!r[i].status && std::fwrite(arena+scoreOffset+i*batchStride,1,scoreBytes,stdout)!=scoreBytes)return 5;
        }
    }
}
