// E368. Separate benchmark client. One warm llama.cpp context per process.
#include <llama.h>
#include <ggml-backend.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using Clock=std::chrono::steady_clock;
static double ms(Clock::time_point start){
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}

int main(int argc,char** argv){
    if(argc!=3 || (strcmp(argv[2],"default") && strcmp(argv[2],"f32") &&
                   strcmp(argv[2],"u4") && strcmp(argv[2],"u16")))return 1;
    ggml_backend_load_all();
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=999;
    auto model=llama_model_load_from_file(argv[1],mp);
    if(!model)return 2;
    auto vocab=llama_vocab_n_tokens(llama_model_get_vocab(model));
    if(vocab!=248320)return 3;
    auto cp=llama_context_default_params();
    cp.n_ctx=cp.n_batch=cp.n_ubatch=64;
    if(!strcmp(argv[2],"u4"))cp.n_ubatch=4;
    if(!strcmp(argv[2],"u16"))cp.n_ubatch=16;
    cp.n_seq_max=1;
    if(!strcmp(argv[2],"f32"))cp.type_k=cp.type_v=GGML_TYPE_F32;
    auto ctx=llama_init_from_model(model,cp);
    if(!ctx || llama_n_ubatch(ctx)!=cp.n_ubatch)return 4;
    fprintf(stderr,"control mode=%s ctx=%u batch=%u ubatch=%u K=%s V=%s flash=%s\n",
            argv[2],llama_n_ctx(ctx),llama_n_batch(ctx),llama_n_ubatch(ctx),
            ggml_type_name(cp.type_k),ggml_type_name(cp.type_v),llama_flash_attn_type_name(cp.flash_attn_type));
    unsigned jobs=0;
    for(;;){
        unsigned header[4];
        size_t bytes=fread(header,1,sizeof header,stdin);
        if(!bytes && feof(stdin))break;
        if(bytes!=sizeof header || ++jobs>64)return 5;
        auto [interval,n,k,eos]=header;
        if(interval!=64 || !n || n>64 || !k || k>64 || n+k-1>64 || eos!=0xffffffffu)return 6;
        std::vector<llama_token> ids(n),out(k);
        if(fread(ids.data(),4,n,stdin)!=n)return 7;
        for(auto id:ids)if(id<0 || id>=vocab)return 8;
        auto start=Clock::now();
        llama_memory_clear(llama_get_memory(ctx),true);
        double cleared=ms(start),first=0,pick=0;
        for(unsigned j=0;j<k;j++){
            if(llama_decode(ctx,llama_batch_get_one(ids.data(),int(ids.size()))))return 9;
            auto scores=llama_get_logits_ith(ctx,-1);
            if(!scores)return 10;
            auto before=Clock::now();
            auto best=std::max_element(scores,scores+vocab);
            if(!std::isfinite(*best))return 11;
            out[j]=llama_token(best-scores);
            pick+=ms(before);
            if(!j)first=ms(start);
            ids.assign(1,out[j]);
        }
        printf("%.7f %.7f %.7f %.7f",ms(start),first,pick,cleared);
        for(auto id:out)printf(" %d",int(id));
        printf("\n");
        if(fflush(stdout))return 12;
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
