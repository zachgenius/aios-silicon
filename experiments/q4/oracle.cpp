// Isolated baseline only. Never linked into the AIOS runner.
#include <llama.h>
#include <ggml-backend.h>
#include "protocol.hpp"

struct Reference {
    llama_model* model;
    llama_context* ctx;
    explicit Reference(const char* path) {
        ggml_backend_load_all();
        llama_backend_init();
        auto mp=llama_model_default_params();
        mp.n_gpu_layers=999;
        model=llama_model_load_from_file(path,mp);
        need(model,"reference model load");
        need(llama_vocab_n_tokens(llama_model_get_vocab(model))==V,"vocab");
        auto cp=llama_context_default_params();
        cp.n_ctx=512; cp.n_batch=128; cp.n_ubatch=128; cp.n_seq_max=1;
        ctx=llama_init_from_model(model,cp);
        need(ctx,"reference context");
    }
    void reset() { llama_memory_clear(llama_get_memory(ctx),true); }
    const float* eval(IDs ids) {
        need(llama_decode(ctx,llama_batch_get_one(ids.data(),int(ids.size())))==0,"decode");
        auto p=llama_get_logits_ith(ctx,-1);
        need(p,"reference logits");
        return p;
    }
    ~Reference(){ llama_free(ctx); llama_model_free(model); llama_backend_free(); }
};
int main(int argc,char** argv) {
    try {
        need(argc==2 || argc==3,"oracle GGUF [capture]");
        Reference model(argv[1]);
        return serve(model,argc==3?argv[2]:nullptr);
    } catch(const std::exception& ex) { std::cerr<<ex.what()<<"\n"; return 1; }
}
