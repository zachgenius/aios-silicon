#pragma once
#include "draft_layout.hpp"
#include <bit>
#include <numeric>

// A single compiled artifact with no Python inference or ML runtime.
// The checkpoint shares the target embedding table and vocabulary projection.
struct DFlash {
    static constexpr unsigned D=2048,K=256,N=8,features=5*D;
    Mapping file;
    Buf parameters,taps,ctx,res,norm,dynamic,filtered,q,att,proj,gate,up,kv,unary,ranked,code;
    unsigned cached=0;
    map<string,Buf> debug;
    bool check=getenv("AIOS_DF_CHECK")!=nullptr;
    template<class Engine>
    DFlash(Engine& m,const string& path):file(path.c_str(),draftStamp) {
        size_t page=getpagesize(),size=(file.size+page-1)/page*page;
        parameters={[m.gpu newBufferWithBytesNoCopy:file.data length:size
                       options:MTLResourceStorageModeShared deallocator:nil]};
        need(parameters.b!=nil,"draft mapping");
        taps=m.alloc(C*features); ctx=m.alloc(C*D);
        res=m.alloc(N*D); norm=m.alloc(N*D); dynamic=m.alloc(N*512);
        filtered=m.alloc(N*D); q=m.alloc(N*D); att=m.alloc(N*D); proj=m.alloc(N*D);
        gate=m.alloc(N*6144); up=m.alloc(N*6144);
        kv=m.alloc(5*2*C*K); unary=m.alloc(N*V); ranked=m.alloc(N*970*16);
        code=m.alloc(N*256);
    }
    Buf param(const string& key) const {
        return {parameters.b,draftTensors.at(key).offset};
    }
    template<class Engine>
    void dense(Engine& m,const string& key,Buf x,Buf y,unsigned n) {
        auto t=draftTensors.at(key+".weight");
        need(t.n==1 && n>0 && x.off+4ull*n*t.w<=x.b.length &&
             y.off+4ull*n*t.h<=y.b.length,"draft matmul dimensions");
        m.dispatch("df_dense",t.h*32,{param(key+".weight"),x,y},{t.w,t.h,n},false,(n+3)/4);
    }
    template<class Engine>
    void capture(Engine& m,unsigned layer) {
        if(layer>=20 && layer<=36 && layer%4==0)
            m.dispatch("df_tap",D,{m.x,taps.at(m.pos*features)},{(layer-20)/4});
    }
    static float bf16(uint16_t a) { return bit_cast<float>(uint32_t(a)<<16); }
    IDs select(int anchor,unsigned count) {
        auto table=[&](const char* name) {
            return reinterpret_cast<const uint16_t*>(file.data+draftTensors.at(name).offset);
        };
        auto pred=table("candidate_selector.predecessor_codebook");
        auto succ=table("candidate_selector.successor_codebook");
        IDs result;
        for(unsigned row=0;row<count;++row) {
            const float* scores=unary.at(row*V).ptr();
            auto ids=reinterpret_cast<const unsigned*>(ranked.at(row*970*16).ptr());
            auto better=[&](unsigned a,unsigned b) {
                return scores[a]>scores[b] || (scores[a]==scores[b] && a<b);
            };
            unsigned top[16];
            for(unsigned j=0;j<970*16;++j) need(ids[j]<V && isfinite(scores[ids[j]]),"draft score");
            partial_sort_copy(ids,ids+970*16,top,top+16,better);
            if(check) {
                vector<unsigned> all(V);
                iota(all.begin(),all.end(),0u);
                partial_sort(all.begin(),all.begin()+16,all.end(),better);
                need(equal(all.begin(),all.begin()+16,top),"sharded top16");
            }
            float best=-INFINITY;
            int next=-1;
            for(unsigned id:top) {
                float delta=0;
                for(unsigned j=0;j<K;++j)
                    delta+=bf16(pred[anchor*K+j])*code.ptr()[row*K+j]*bf16(succ[id*K+j]);
                float score=scores[id]+delta;
                need(isfinite(score),"draft transition");
                if(score>best) { best=score; next=id; }
            }
            anchor=next;
            result.push_back(next);
        }
        return result;
    }
    template<class Engine>
    IDs predict(Engine& m,int anchor,unsigned count) {
        unsigned start=m.pos,n=count+1,old=cached;
        need(count>0 && n<=N && old<start && start+n<=C,"draft positions");
        for(unsigned i=0;i<n;++i)
            m.embedding("token_embd.weight",i?248077:anchor,res.at(i*D).ptr());
        auto command=[m.queue commandBuffer];
        m.enc=[command computeCommandEncoder];
        need(m.enc!=nil,"draft encoder");
        bool audit=check && count==7 && !old && debug.empty();
        auto save=[&](string tag,Buf input,unsigned size) {
            if(!audit) return;
            auto copy=m.alloc(size);
            m.dispatch("copy_scores",size,{input,copy},{},true);
            debug[tag]=copy;
        };
        unsigned fresh=start-old;
        m.batch=fresh;
        dense(m,"fc",taps.at(old*features),ctx.at(old*D),fresh);
        m.dispatch("df_rms",32,{ctx.at(old*D),param("hidden_norm.weight"),ctx.at(old*D)},{D});
        save("ctx",ctx,start*D);
        for(unsigned layer=0;layer<5;++layer) {
            string b="layers."+to_string(layer)+".",a=b+"self_attn.";
            Buf keys=kv.at(layer*2*C*K),values=keys.at(C*K);
            auto fill=[&](Buf input,unsigned base,unsigned len) {
                m.batch=len;
                dense(m,a+"k_proj",input,keys.at(base*K),len);
                dense(m,a+"v_proj",input,values.at(base*K),len);
                m.dispatch("df_rope",2*32,{keys.at(base*K),param(a+"k_norm.weight")},{base});
            };
            // Provisional KV occupies the suffix. New confirmed context always overwrites it.
            fill(ctx.at(old*D),old,fresh);
            m.batch=n;
            auto prepare=[&](const string& op,const string& ln) {
                m.dispatch("df_rms",32,{res,param(b+ln+".weight"),norm},{D});
                dense(m,b+op+"_conv.kernel_projection",norm,dynamic,n);
                m.dispatch("df_conv",D,{norm,dynamic,param(b+op+"_conv.base_kernel"),filtered},{0});
            };
            auto finish=[&](const string& op) {
                m.dispatch("df_conv",D,{proj,dynamic,param(b+op+"_conv.base_kernel"),res},{1});
            };
            prepare("attention","input_layernorm");
            save(b+"pre",filtered,n*D);
            fill(filtered,start,n);
            dense(m,a+"q_proj",filtered,q,n);
            m.dispatch("df_rope",16*32,{q,param(a+"q_norm.weight")},{start});
            save(b+"q",q,n*D);
            m.dispatch("df_attention",16*32,{q,keys,values,att},{start});
            save(b+"att",att,n*D);
            dense(m,a+"o_proj",att,proj,n);
            finish("attention");
            save(b+"mid",res,n*D);
            prepare("mlp","post_attention_layernorm");
            dense(m,b+"mlp.gate_proj",filtered,gate,n);
            dense(m,b+"mlp.up_proj",filtered,up,n);
            m.dispatch("activate",6144,{gate,up});
            dense(m,b+"mlp.down_proj",gate,proj,n);
            finish("mlp");
            save(b+"end",res,n*D);
        }
        m.batch=count;
        m.dispatch("df_rms",32,{res.at(D),param("norm.weight"),norm},{D});
        dense(m,"candidate_selector.hidden_projection",norm,code,count);
        m.dispatch("vocab4",32*V,{m.weight("output"),norm,unary},{count},false,(count+3)/4);
        m.dispatch("df_candidates",32*970,{unary,ranked});
        m.finish(command);
        m.batch=1;
        cached=start;
        auto path=select(anchor,count);
        if(audit) {
            fprintf(stderr,"proposal");
            for(int token:path) fprintf(stderr," %d",token);
            fprintf(stderr,"\n");
        }
        if(check && old) {
            // A cold prefix rebuild must reproduce incremental draft KV and the selected path.
            vector<float> reference(norm.ptr(),norm.ptr()+count*D);
            cached=0;
            auto rebuilt=predict(m,anchor,count);
            need(path==rebuilt && equal(reference.begin(),reference.end(),norm.ptr()),"draft cache mismatch");
        }
        return path;
    }
};
