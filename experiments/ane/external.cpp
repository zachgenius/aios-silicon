// E224 benchmark only. Two distinct sequences in one llama.cpp decode batch.
#include <llama.h>
#include <ggml-backend.h>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <vector>
using namespace std;
using Clock=chrono::steady_clock;
static void check(bool ok){if(!ok)throw runtime_error("external batch");}
int main(int argc,char** argv){
    try{
        check(argc==2);
        ggml_backend_load_all();
        llama_backend_init();
        auto mp=llama_model_default_params();
        mp.n_gpu_layers=999;
        auto model=llama_model_load_from_file("build/capture/perf/compare.gguf",mp);
        check(model && llama_vocab_n_tokens(llama_model_get_vocab(model))==151936);
        auto cp=llama_context_default_params();
        cp.n_ctx=2*4352;cp.n_seq_max=2;cp.n_batch=cp.n_ubatch=512;cp.kv_unified=false;
        if(string(argv[1])=="f32")cp.type_k=cp.type_v=GGML_TYPE_F32;
        else check(string(argv[1])=="default");
        auto ctx=llama_init_from_model(model,cp);
        check(ctx && llama_n_ctx_seq(ctx)>=4160);
        auto batch=llama_batch_init(512,0,1);
        auto put=[&](unsigned r,int id,int pos,bool logits){
            int i=batch.n_tokens++;
            batch.token[i]=id;batch.pos[i]=pos;
            batch.n_seq_id[i]=1;batch.seq_id[i][0]=r;batch.logits[i]=logits;
        };
        auto best=[&](int i){
            auto p=llama_get_logits_ith(ctx,i);
            check(p);
            return int(max_element(p,p+151936)-p);
        };
        unsigned h[4],jobs=0;
        while(cin.read((char*)h,sizeof h)){
            check(++jobs<=32 && h[2]>=2 && h[2]<=64 && !h[3]);
            vector<unsigned> ids[2],out[2];
            for(int r=0;r<2;r++){
                check(h[r] && h[r]<=4096);
                ids[r].resize(h[r]);
                check(bool(cin.read((char*)ids[r].data(),4*h[r])));
                for(auto id:ids[r])check(id<151669);
            }
            llama_memory_clear(llama_get_memory(ctx),true);
            auto t=Clock::now();
            for(unsigned r=0;r<2;r++){
                for(unsigned p=0;p<h[r];){
                    batch.n_tokens=0;
                    do{
                        put(r,ids[r][p],p,p+1==h[r]);
                        p++;
                    }while(p<h[r] && batch.n_tokens<512);
                    check(!llama_decode(ctx,batch));
                }
                out[r].push_back(best(batch.n_tokens-1));
            }
            auto first=Clock::now();
            for(unsigned j=1;j<h[2];j++){
                batch.n_tokens=0;
                for(unsigned r=0;r<2;r++)put(r,out[r].back(),h[r]+j-1,true);
                check(!llama_decode(ctx,batch));
                for(int r=0;r<2;r++)out[r].push_back(best(r));
            }
            auto end=Clock::now();
            cout<<chrono::duration<double,milli>(first-t).count()<<" "<<chrono::duration<double,milli>(end-first).count();
            for(auto& row:out)for(auto id:row)cout<<" "<<id;
            cout<<endl;
        }
        check(cin.eof() && !cin.gcount());
        llama_batch_free(batch);
        llama_free(ctx);llama_model_free(model);llama_backend_free();
    }catch(const exception& e){cerr<<e.what()<<endl;return 1;}
}
