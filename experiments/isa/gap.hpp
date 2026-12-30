// Benchmark-only graph inspection. The observer never requests tensor contents.
#include <cstdlib>
#include <map>
#include <string>

struct Gap {
    bool inspect=std::getenv("AIOS_INSPECT")!=nullptr;
    bool decoding=false;
    std::map<std::string,std::pair<size_t,int64_t>> stats;

    static bool observe(ggml_tensor* t,bool ask,void* opaque){
        auto& self=*static_cast<Gap*>(opaque);
        if(!ask || !self.decoding)return !ask;
        auto a=t->src[0];
        bool cast=a && a->type!=t->type && (t->op==GGML_OP_CPY || t->op==GGML_OP_DUP || t->op==GGML_OP_CONT);
        if(!cast && t->op!=GGML_OP_FLASH_ATTN_EXT && t->op!=GGML_OP_SOFT_MAX)return false;
        std::string name=ggml_op_name(t->op);
        for(unsigned i=0;i<3 && t->src[i];i++){
            auto x=t->src[i];
            name+=" "+std::string(ggml_type_name(x->type))+"["+std::to_string(ggml_nelements(x))+"]";
        }
        auto& [count,elements]=self.stats[name+" -> "+ggml_type_name(t->type)];
        count++;
        elements+=ggml_nelements(t);
        return false;
    }
    unsigned configure(llama_context_params& cp){
        const char* raw=std::getenv("AIOS_EXTERNAL");
        std::string mode=raw?raw:"";
        bool plain=mode=="plain16" || mode=="plain32";
        if(!plain && mode!="default" && mode!="batch256" && mode!="off16" && mode!="off32" && mode!="auto32")
            throw std::runtime_error("control mode");
        if(plain || mode=="batch256")cp.n_batch=cp.n_ubatch=256;
        if(plain || mode=="off16" || mode=="off32")cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
        if(mode=="plain32" || mode=="off32" || mode=="auto32")cp.type_k=cp.type_v=GGML_TYPE_F32;
        if(inspect){
            cp.cb_eval=observe;
            cp.cb_eval_user_data=this;
        }
        std::cerr<<"control "<<mode<<" inspect="<<inspect<<" batch="<<cp.n_batch<<"\n";
        return cp.n_batch;
    }
    void report(){
        for(auto& [name,v]:stats)
            std::cerr<<"graph "<<name<<" calls="<<v.first<<" elements="<<v.second<<"\n";
    }
};
