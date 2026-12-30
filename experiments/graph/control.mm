// Benchmark only. Build separate binaries so AIOS has no llama.cpp linkage.
#include <algorithm>
#include <chrono>
#include <iostream>
#include <vector>
#include <stdexcept>
#include <cmath>
#ifdef AIOS_AOT
#include "../aot/image.hpp"
#else
#include <llama.h>
#include <ggml-backend.h>
#endif

using Timer=std::chrono::steady_clock;
using IDs=std::vector<unsigned>;
static double elapsed(Timer::time_point start) {
    return std::chrono::duration<double,std::milli>(Timer::now()-start).count();
}

#ifndef AIOS_AOT
#ifdef AIOS_GAP
#include "../isa/gap.hpp"
#endif
struct Reference {
#ifdef AIOS_GAP
    Gap gap;
#endif
    unsigned chunk=512;
    llama_model *model;
    llama_context *ctx;
    Reference() {
        ggml_backend_load_all();
        llama_backend_init();
        auto mp=llama_model_default_params();
        mp.n_gpu_layers=999;
        model=llama_model_load_from_file("build/capture/perf/compare.gguf",mp);
        if(!model || llama_vocab_n_tokens(llama_model_get_vocab(model))!=151936)
            throw std::runtime_error("external control");
        auto cp=llama_context_default_params();
#ifdef AIOS_LONG_CONTROL
#ifdef AIOS_4K
        cp.n_ctx=4352;
#ifdef AIOS_CACHE_f32
        cp.type_k=cp.type_v=GGML_TYPE_F32;
#endif
#else
        cp.n_ctx=33024;
#endif
        cp.n_batch=512;
        cp.n_ubatch=512;
#else
        cp.n_ctx=512;
        cp.n_batch=128;
        cp.n_ubatch=128;
#endif
        cp.n_seq_max=1;
#ifdef AIOS_GAP
        chunk=gap.configure(cp);
#endif
        ctx=llama_init_from_model(model,cp);
        if(!ctx) throw std::runtime_error("context");
    }
    ~Reference() {llama_free(ctx); llama_model_free(model); llama_backend_free();}
    IDs run(const IDs& prompt,unsigned count,double& first,Timer::time_point start) {
#ifndef AIOS_LONG_CONTROL
        llama_memory_clear(llama_get_memory(ctx),true);
#endif
        std::vector<llama_token> tokens(prompt.begin(),prompt.end());
#ifdef AIOS_LONG_CONTROL
        size_t offset=0;
        while(tokens.size()-offset>chunk){
            if(llama_decode(ctx,llama_batch_get_one(tokens.data()+offset,chunk)))
                throw std::runtime_error("prompt");
            offset+=chunk;
        }
        tokens.erase(tokens.begin(),tokens.begin()+offset);
#endif
        IDs out;
        for(unsigned i=0;i<count;i++) {
#ifdef AIOS_GAP
            gap.decoding=gap.inspect && i==1;
#endif
            if(llama_decode(ctx,llama_batch_get_one(tokens.data(),int(tokens.size()))))
                throw std::runtime_error("decode");
            const auto scores=llama_get_logits_ith(ctx,-1);
            if(!scores) throw std::runtime_error("logits");
#ifdef AIOS_GAP
            if(gap.inspect)std::cout.write(reinterpret_cast<const char*>(scores),151936*sizeof(float));
#endif
            auto best=std::max_element(scores,scores+151936)-scores;
            out.push_back(best);
            if(!i) first=elapsed(start);
#ifndef AIOS_LONG_CONTROL
            if(best==151645 || best==151643) break;
#endif
            tokens.assign(1,best);
        }
        return out;
    }
};
#endif

int main() {
    try {
#ifdef AIOS_AOT
        @autoreleasepool {
        qaot::Image engine("build/aot/qwen");
#else
        Reference engine;
#endif
        unsigned count,n;
        while(std::cin>>count>>n) {
#ifdef AIOS_LONG_CONTROL
#ifdef AIOS_4K
            if(n>4096) throw std::runtime_error("4K input cap");
#endif
            if(!n || n>32768 || !count || count>64) throw std::runtime_error("counts");
            llama_memory_clear(llama_get_memory(engine.ctx),true);
#else
            if(!n || !count || n+count>64) throw std::runtime_error("counts");
#endif
            IDs prompt(n);
            for(auto& x:prompt) if(!(std::cin>>x) || x>=151669) throw std::runtime_error("ids");
            double first=0;
#ifdef AIOS_AOT
            @autoreleasepool {
            auto before=Timer::now();
            auto one=engine.run(prompt,1);
            first=elapsed(before);
            auto start=Timer::now();
            auto out=engine.run(prompt,count);
#else
            auto start=Timer::now();
            auto out=engine.run(prompt,count,first,start);
#endif
            auto total=elapsed(start);
#ifdef AIOS_GAP
            if(engine.gap.inspect){
                engine.gap.report();
                return 0;
            }
#endif
#ifdef AIOS_AOT
            if(one.at(0)!=out.at(0)) throw std::runtime_error("one-token mismatch");
#endif
            std::cout<<first<<" "<<total;
            for(auto x:out) std::cout<<" "<<x;
            std::cout<<std::endl;
#ifdef AIOS_AOT
            }
#endif
        }
#ifdef AIOS_AOT
        }
#endif
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<"\n";
        return 1;
    }
}
