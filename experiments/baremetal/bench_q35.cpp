// E601. Identical token IDs, greedy sampling and fixed-length requests.
// Build twice: link the generated engine, or link a separate llama.cpp control.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>
#include "request.h"
#ifdef PEER_LLAMA
#include <llama.h>
#else
#include "layout.h"
extern "C" void team_init(unsigned), team_worker(unsigned), team_ready(unsigned), team_finish();
extern "C" void infer(Request*,unsigned char*);
#ifdef AIOS_CONTEXT_BENCH
extern "C" unsigned long long prediction_clock();
#endif
extern "C" void team_timeout(){std::abort();}
extern "C" int aios_cancel(){return 0;}
#endif

using Clock=std::chrono::steady_clock;
static unsigned long long tsc(){
    unsigned a,b;
    asm volatile("lfence; rdtsc":"=a"(a),"=d"(b)::"memory");
    return ((unsigned long long)b<<32)|a;
}

int main(int argc,char** argv){
    bool split=argc==4 && std::strcmp(argv[3],"--split")==0;
#ifdef PEER_LLAMA
    bool audit=argc==4 && std::strcmp(argv[3],"--scale-scores")==0;
#else
    constexpr bool audit=false;
#endif
#ifdef AIOS_CONTEXT_BENCH
    static_assert(AIOS_CONTEXT_BENCH>=2048 && AIOS_CONTEXT_BENCH<=maxPrompt);
    if(argc!=4 || std::strcmp(argv[3],"--context"))return 1;
    constexpr bool scale=true;
#elif defined(AIOS_FEEDBACK_BENCH)
    bool feedback=argc==4 && std::strcmp(argv[3],"--feedback")==0;
    bool scale=feedback || audit || (argc==4 && std::strcmp(argv[3],"--scale")==0);
#else
    bool scale=audit || (argc==4 && std::strcmp(argv[3],"--scale")==0);
#endif
    if(argc!=3 && !split && !scale)return 1;
#ifndef AIOS_CONTEXT_BENCH
    if(scale && maxPrompt!=2048)return 1;
#endif
    unsigned n=std::atoi(argv[2]);
    if(n!=1 && n!=2 && n!=4)return 2;
    const char* name;
#ifdef PEER_LLAMA
    name="llama";
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=0;
    auto model=llama_model_load_from_file(argv[1],mp);
    if(!model)return 3;
    int vocab=llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto cp=llama_context_default_params();
#ifdef AIOS_CONTEXT_BENCH
    cp.n_ctx=cp.n_batch=cp.n_ubatch=AIOS_CONTEXT_BENCH;
    if(const char* size=std::getenv("AIOS_UBATCH")){
        char* end=nullptr;
        long count=std::strtol(size,&end,10);
        if(*end || count<32 || count>AIOS_CONTEXT_BENCH || count%32)return 13;
        cp.n_ubatch=unsigned(count);
    }
#else
    cp.n_ctx=cp.n_batch=cp.n_ubatch=scale?2048:128;
#endif
    cp.n_threads=cp.n_threads_batch=n;
    cp.type_k=cp.type_v=GGML_TYPE_F32;
    auto ctx=llama_init_from_model(model,cp);
    if(!ctx)return 4;
#else
    name="native";
    auto mem=std::vector<unsigned char>(dataBytes);
    auto f=std::fopen(argv[1],"rb");
    if(!f || std::fread(mem.data(),1,weightBytes,f)!=weightBytes)return 3;
    std::fclose(f);
    std::thread threads[3];
    team_init(n);
    for(unsigned i=1;i<n;i++){
        threads[i-1]=std::thread(team_worker,i);
        team_ready(i);
    }
#endif
    auto calibrate=[&](){
        auto before=Clock::now();
        auto t=tsc();
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        auto delta=tsc()-t;
        auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-before).count();
        std::printf("CAL %s %u %llu %lld\n",name,n,delta,(long long)ns);
    };
    if(!scale)calibrate();
    // Public Qwen3-0.6B tokenizer, add_special_tokens=false.
    std::vector<std::vector<unsigned>> prompts={{785,6722,315,15344,374},{3966,1899},
        {785,7772,11580,304,279,12941,1849,374}};
    if(split){
        prompts[0]={6471};
        prompts[1].clear();
        for(unsigned i=0;i<32;i++)prompts[1].push_back(1+(i*331+650)%30000);
        prompts[2]=prompts[1];
    }
    std::vector<unsigned> limits=split?std::vector<unsigned>{32,1,32}:std::vector<unsigned>{8,8,8};
    if(scale){
        prompts={{6471}};
        limits={8,1,32,1,1,1};
        for(unsigned len:{32,32,128,512,2048}){
            prompts.emplace_back();
            for(unsigned i=0;i<len;i++)prompts.back().push_back(1+(i*331+650)%30000);
        }
    }
#ifdef AIOS_FEEDBACK_BENCH
    if(feedback){
        prompts={{6471},{6471},prompts[4],prompts[4]};
        limits={1,64,1,64};
    }
#ifdef PEER_LLAMA
    // E726. Evaluate the same histories even if the peer's greedy choice
    // differs. Read once outside timing and still report actual predictions.
    unsigned history[2][64]{};
    if(feedback){
        if(std::fread(history,sizeof(unsigned),128,stdin)!=128 || std::getc(stdin)!=EOF)return 10;
        for(auto& row:history)for(unsigned token:row)if(token>=unsigned(vocab))return 11;
    }
#endif
#endif
#ifdef AIOS_CONTEXT_BENCH
    // One warmup and two independent requests. The peer can also replay
    // shorter histories in its original, fully allocated context.
    unsigned positions=AIOS_CONTEXT_BENCH;
#ifdef PEER_LLAMA
    if(const char* requested=std::getenv("AIOS_CONTEXT_POSITIONS")){
        char* end=nullptr;
        long count=std::strtol(requested,&end,10);
        if(*end || count>AIOS_CONTEXT_BENCH || (count!=2048 && count!=4096 && count!=8192))return 14;
        const char* expected=std::getenv("AIOS_CONTEXT_CAPACITY");
        if(!expected || std::strtol(expected,&end,10)!=AIOS_CONTEXT_BENCH || *end)return 14;
        positions=unsigned(count);
    }
#endif
    prompts={{},{},{}};
    limits={8,64,64};
    for(unsigned i=0;i<3;i++)
        for(unsigned j=0;j<(i?positions-63:128);j++)
            prompts[i].push_back(1+(j*331+650)%30000);
#ifdef PEER_LLAMA
#ifdef AIOS_TEXT_PANEL
    // Read one exact prompt before the 64 replay IDs. Both samples and
    // the warmup use the same prefix as the two guest programs.
    if(const char* value=std::getenv("AIOS_TEXT_LENGTH")){
        char* end=nullptr;
        long count=std::strtol(value,&end,10);
        if(*end || count<1 || count>positions-63)return 14;
        prompts[1].resize(count);
        prompts[0].resize(std::min(128L,count));
    }
    auto& text=prompts[1];
    if(std::fread(text.data(),sizeof(unsigned),text.size(),stdin)!=text.size())return 10;
    for(auto token:text)if(token>=unsigned(vocab))return 11;
    prompts[2]=text;
    std::copy_n(text.begin(),prompts[0].size(),prompts[0].begin());
#endif
    unsigned replay[64];
    if(std::fread(replay,sizeof(unsigned),64,stdin)!=64 || std::getc(stdin)!=EOF)return 10;
    for(auto token:replay)if(token>=unsigned(vocab))return 11;
#endif
    unsigned rounds=1;
#else
    unsigned rounds=scale?4:5;
#endif
    for(unsigned rep=0;rep<rounds;rep++)for(unsigned i=0;i<prompts.size();i++){
        Request r{};
        r.n=prompts[i].size();
        r.limit=limits[i];
        r.eos=~0u;
        std::copy(prompts[i].begin(),prompts[i].end(),r.ids);
        unsigned checksum=0;
#ifdef PEER_LLAMA
        std::vector<llama_token> ids(prompts[i].begin(),prompts[i].end());
        llama_memory_clear(llama_get_memory(ctx),true);
#else
        std::memset(mem.data()+weightBytes,0,dataBytes-weightBytes);
#endif
#ifdef AIOS_CONTEXT_BENCH
        unsigned long long prediction=0;
#endif
        auto start=tsc();
#ifdef PEER_LLAMA
        for(unsigned j=0;j<r.limit;j++){
            if(llama_decode(ctx,llama_batch_get_one(ids.data(),int(ids.size()))))return 5;
            const float* scores=llama_get_logits_ith(ctx,-1);
            if(!scores)return 6;
            if(audit && i==1){
                // Same context and preceding warmup as the 32+1 comparison.
                bool ok=std::fwrite(scores,sizeof(float),vocab,stdout)==size_t(vocab);
                llama_free(ctx);
                llama_model_free(model);
                llama_backend_free();
                return ok?0:9;
            }
            auto best=std::max_element(scores,scores+vocab);
            if(!std::isfinite(*best))return 7;
            ids.assign(1,static_cast<int>(best-scores));
            r.output[r.count++]=ids[0];
#ifdef AIOS_CONTEXT_BENCH
            if(j==0)prediction=tsc();
            if(i)ids[0]=replay[j];
#endif
#ifdef AIOS_FEEDBACK_BENCH
            if(feedback)ids[0]=history[i/2][j];
#endif
        }
#else
        infer(&r,mem.data());
#endif
        auto elapsed=tsc()-start;
        if(r.status || r.count!=r.limit)return 8;
#ifdef AIOS_CONTEXT_BENCH
#ifndef PEER_LLAMA
        prediction=prediction_clock();
#endif
        if(prediction<=start || prediction-start>=elapsed)return 12;
#endif
#ifndef PEER_LLAMA
        checksum=2166136261u;
        for(size_t j=0;j<scoreBytes;j++)checksum=(checksum^mem[scoreOffset+j])*16777619u;
#endif
        if(audit)continue;
        std::printf("TRIAL %s %u %u %u %llu %u",name,n,rep,i,elapsed,checksum);
#ifdef AIOS_CONTEXT_BENCH
        std::printf(" %llu",prediction-start);
#endif
        for(unsigned j=0;j<r.count;j++)std::printf(" %u",r.output[j]);
        std::puts("");
        std::fflush(stdout);
        if(scale && !rep && !i)calibrate();
    }
#ifdef PEER_LLAMA
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
#else
    team_finish();
    for(auto& th:threads)if(th.joinable())th.join();
#endif
}
