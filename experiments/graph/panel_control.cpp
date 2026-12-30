// External benchmark only. Identical wire format to panel.mm.
#include <llama.h>
#include <ggml-backend.h>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <stdexcept>

static void require(bool ok){if(!ok)throw std::runtime_error("llama control");}
struct Request { unsigned n[4], option[4], ids[4][64]; };
static_assert(sizeof(Request)==264*4);

int main(int argc,char** argv){
    try {
        require(argc==3);
        std::string mode=argv[1];
        bool profile=mode=="profile";
        bool shared=mode=="shared", trie=mode=="trie", serial=mode=="serial" || profile;
        require(shared || trie || serial || mode=="batch");
        ggml_backend_load_all();
        llama_backend_init();
        auto mp=llama_model_default_params();
        mp.n_gpu_layers=999;
        auto model=llama_model_load_from_file(argv[2],mp);
        require(model && llama_vocab_n_tokens(llama_model_get_vocab(model))==151936);
        auto cp=llama_context_default_params();
        cp.n_ctx=serial?512:1024;
        cp.n_batch=cp.n_ubatch=256;
        cp.n_seq_max=serial?1:4;
        cp.kv_unified=true;
        auto ctx=llama_init_from_model(model,cp);
        require(ctx);
        auto b=llama_batch_init(256,0,4);
        Request q;
        unsigned jobs=0;
        for(;;){
            if(profile){
                unsigned hdr[2];
                auto count=fread(hdr,1,sizeof(hdr),stdin);
                if(!count && feof(stdin))break;
                require(count==sizeof(hdr) && ++jobs<=64 && hdr[0] && hdr[0]<=64 && hdr[1]==1);
                llama_token ids[64];
                require(fread(ids,4,hdr[0],stdin)==hdr[0]);
                for(unsigned j=0;j<hdr[0];j++)require(ids[j]>=0 && ids[j]<151936);
                llama_memory_clear(llama_get_memory(ctx),false);
                require(!llama_decode(ctx,llama_batch_get_one(ids,hdr[0])));
                auto logits=llama_get_logits_ith(ctx,-1);
                require(logits && fwrite(logits,4,151936,stdout)==151936 && !fflush(stdout));
                continue;
            }
            auto count=fread(&q,1,sizeof(q),stdin);
            if(!count && feof(stdin))break;
            require(count==sizeof(q) && ++jobs<=64);
            for(unsigned r=0;r<4;r++){
                require(q.n[r] && q.n[r]<=64 && q.option[r]<151936);
                for(unsigned j=0;j<q.n[r];j++)require(q.ids[r][j]<151936);
            }
            float result[4][4];
            unsigned prefix=0;
            if(shared){
                // Leave at least one independent row per sequence for logits.
                for(;;prefix++){
                    bool same=true;
                    for(unsigned r=0;r<4;r++)
                        if(prefix+1>=q.n[r] || q.ids[r][prefix]!=q.ids[0][prefix])same=false;
                    if(!same)break;
                }
            }
            unsigned stride=serial?1:4;
            for(unsigned first=0;first<4;first+=stride){
                llama_memory_clear(llama_get_memory(ctx),false);
                b.n_tokens=0;
                auto add=[&](unsigned row,unsigned pos,int seq,bool output){
                    auto i=b.n_tokens++;
                    b.token[i]=q.ids[row][pos];
                    b.pos[i]=pos;
                    b.n_seq_id[i]=seq<0?4:1;
                    for(int k=0;k<b.n_seq_id[i];k++)b.seq_id[i][k]=seq<0?k:seq;
                    b.logits[i]=output;
                    return i;
                };
                for(unsigned j=0;j<prefix;j++)add(0,j,-1,false);
                int last[4]={};
                if(trie){
                    std::unordered_map<uint64_t,int> nodes;
                    for(unsigned r=0;r<4;r++){
                        int parent=256;
                        for(unsigned j=0;j<q.n[r];j++){
                            uint64_t key=(uint64_t(parent)<<32)|q.ids[r][j];
                            auto [it,fresh]=nodes.try_emplace(key,b.n_tokens);
                            int row=it->second;
                            if(fresh)require(row==add(r,j,r,false));
                            else {
                                require(b.n_seq_id[row]<4);
                                b.seq_id[row][b.n_seq_id[row]++]=r;
                            }
                            parent=row;
                        }
                        b.logits[parent]=true;
                        last[r]=parent;
                    }
                }else{
                    for(unsigned r=first;r<first+stride;r++)
                        for(unsigned j=prefix;j<q.n[r];j++)
                            last[r]=add(r,j,r-first,j+1==q.n[r]);
                }
                require(!llama_decode(ctx,b));
                for(unsigned r=first;r<first+stride;r++){
                    auto logits=llama_get_logits_ith(ctx,last[r]);
                    require(logits);
                    for(unsigned c=0;c<4;c++)result[r][c]=logits[q.option[c]];
                }
            }
            require(fwrite(result,4,16,stdout)==16 && !fflush(stdout));
        }
        require(jobs && !ferror(stdin));
        llama_batch_free(b);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 0;
    }catch(const std::exception& e){fprintf(stderr,"%s\n",e.what());return 1;}
}
