// E403 reference only. One llama.cpp prefill, then one batched decode per depth.
#include <llama.h>
#include <ggml-backend.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <vector>

using Clock = std::chrono::steady_clock;
static double ms(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}

// Diagnostic only. Observe scheduled argmax buffers without reading logits.
static bool inspect(ggml_tensor * t, bool ask, void *) {
    if (ask && t->op==GGML_OP_ARGMAX) {
        fprintf(stderr,"argmax %s count=%lld input=%lld\n",
                t->buffer ? ggml_backend_buffer_name(t->buffer) : "unknown",
                (long long)ggml_nelements(t),(long long)t->src[0]->ne[0]);
    }
    return false;
}

int main(int argc, char** argv) {
    if (argc!=4) return 1;
    const bool audit=!strcmp(argv[2],"inspect");
    const bool backend=audit || !strcmp(argv[2],"backend");
    const bool spare=backend || !strcmp(argv[2],"spare");
    if (!spare && strcmp(argv[2],"default") && strcmp(argv[2],"f32")) return 1;
    unsigned width = !strcmp(argv[3],"4") ? 4 : !strcmp(argv[3],"8") ? 8 : 0;
    if (!width) return 1;
    ggml_backend_load_all();
    llama_backend_init();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=999;
    auto model=llama_model_load_from_file(argv[1],mp);
    if (!model) return 2;
    const int vocab=llama_vocab_n_tokens(llama_model_get_vocab(model));
    if (vocab!=248320) return 3;
    auto cp=llama_context_default_params();
    // Keep the prefix unsampled for top-b ranking. Never reconfigure a
    // sampler inside a request. The spare host control uses identical slots.
    const unsigned prefix_id=spare ? width : 0;
    cp.n_seq_max=width+spare;
    cp.n_ctx=64*cp.n_seq_max;
    llama_sampler_seq_config chains[8]{};
    if (backend) {
        for (unsigned j=0;j<width;j++) {
            auto chain=llama_sampler_chain_init(llama_sampler_chain_default_params());
            llama_sampler_chain_add(chain,llama_sampler_init_greedy());
            chains[j]={llama_seq_id(j),chain};
        }
        cp.samplers=chains;
        cp.n_samplers=width;
        if (audit) cp.cb_eval=inspect;
    }
    cp.n_batch=cp.n_ubatch=64;
    cp.kv_unified=true;
    if (!strcmp(argv[2],"f32")) cp.type_k=cp.type_v=GGML_TYPE_F32;
    auto ctx=llama_init_from_model(model,cp);
    if (!ctx || llama_n_ubatch(ctx)!=64) return 4;
    auto mem=llama_get_memory(ctx);
    auto batch=llama_batch_init(64,0,1);
    fprintf(stderr,"control mode=%s unified ctx=%u ubatch=%u width=%u K=%s V=%s\n",
            argv[2],llama_n_ctx(ctx),llama_n_ubatch(ctx),width,
            ggml_type_name(cp.type_k),ggml_type_name(cp.type_v));
    std::vector<llama_token> order(vocab);
    unsigned jobs=0;
    for (;;) {
        unsigned header[4];
        size_t bytes=fread(header,1,sizeof header,stdin);
        if (!bytes && feof(stdin)) break;
        if (bytes!=sizeof header || ++jobs>64) return 5;
        auto [n,b,k,eos]=header;
        if (!n || n>64 || b!=width || !k || k>64 || n+b*k>64 || eos!=0xffffffffu) return 6;
        if (fread(batch.token,4,n,stdin)!=n) return 7;
        for (unsigned i=0;i<n;i++) if (batch.token[i]<0 || batch.token[i]>=vocab) return 8;
        auto start=Clock::now();
        llama_memory_clear(mem,true);
        batch.n_tokens=n;
        for (unsigned i=0;i<n;i++) {
            batch.pos[i]=i;
            batch.n_seq_id[i]=1;
            batch.seq_id[i][0]=prefix_id;
            batch.logits[i]=(i+1==n);
        }
        if (llama_decode(ctx,batch)) return 9;
        auto logits=llama_get_logits_ith(ctx,-1);
        if (!logits || !std::all_of(logits,logits+vocab,[](float x){return std::isfinite(x);})) return 10;
        std::iota(order.begin(),order.end(),0);
        std::partial_sort(order.begin(),order.begin()+b,order.end(),[&](int a,int c){
            return logits[a]==logits[c] ? a<c : logits[a]>logits[c];
        });
        float scores[8];
        llama_token out[8][16];
        for (unsigned j=0;j<b;j++) {
            scores[j]=logits[order[j]];
            if (spare || j) llama_memory_seq_cp(mem,prefix_id,j,-1,-1);
            if (llama_memory_seq_pos_max(mem,j)!=int(n)-1) return 11;
        }
        double prefix=ms(start);
        batch.n_tokens=b;
        for (unsigned i=0;i<k;i++) {
            for (unsigned j=0;j<b;j++) {
                batch.token[j]=i ? out[j][i-1] : order[j];
                batch.pos[j]=n+i;
                batch.n_seq_id[j]=1;
                batch.seq_id[j][0]=j;
                batch.logits[j]=1;
            }
            if (llama_decode(ctx,batch)) return 12;
            for (unsigned j=0;j<b;j++) {
                if (backend) {
                    auto token=llama_get_sampled_token_ith(ctx,j);
                    if (token<0 || token>=vocab) return 16;
                    out[j][i]=token;
                    continue;
                }
                auto s=llama_get_logits_ith(ctx,j);
                if (!s) return 13;
                auto best=std::max_element(s,s+vocab);
                if (!std::isfinite(*best)) return 14;
                out[j][i]=llama_token(best-s);
            }
        }
        printf("%u %u %.7f %.7f",1+k,b,ms(start),prefix);
        for (unsigned j=0;j<b;j++) {
            printf(" %d %.9g %u",order[j],scores[j],k);
            for (unsigned i=0;i<k;i++) printf(" %d",out[j][i]);
        }
        if (printf("\n")<0 || fflush(stdout)) return 15;
    }
    llama_batch_free(batch);
    llama_free(ctx);
    if (backend) for (unsigned j=0;j<width;j++) llama_sampler_free(chains[j].sampler);
    llama_model_free(model);
    llama_backend_free();
}
