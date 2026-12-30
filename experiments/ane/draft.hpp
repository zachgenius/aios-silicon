// E207. Nearest-context proposals. Only the GPU tape can publish tokens.
#include "rank.hpp"
#ifdef AIOS_LEARNED
#include "heads.hpp"
#endif
struct Draft {
    unique_ptr<Ranker> net;
    array<unsigned,128*3> tokens;
    unsigned route=0;
#ifdef AIOS_POLICY
#include "policy.inc"
#ifdef AIOS_LEARNED
    static constexpr unsigned limit=8;
    unique_ptr<Heads> arm,ane;
#else
    static constexpr unsigned limit=6;
#endif
    bool exact(const vector<unsigned>& prompt,const batch::Tape* t,unsigned* out){
        unsigned n=prompt.size(),end=n+t->count;
        if(!share || end<4 || n>4096)return false;
        auto at=[&](unsigned i){return i<n?prompt[i]:t->output[i-n];};
        unsigned key[4];
        for(unsigned i=0;i<4;i++)key[i]=at(end-4+i);
        // Recent exact matches in this request take precedence. No history
        // from other jobs and no target logits enter the proposal table.
        for(int j=int(end)-7;j>=0;j--){
            unsigned i=0;
            while(i<4 && at(j+i)==key[i])i++;
            if(i==4){
                for(unsigned k=0;k<3;k++)out[k]=at(j+4+k);
                return true;
            }
        }
        for(const auto& item:dictionary)if(!memcmp(key,item,sizeof key)){
            for(unsigned k=0;k<3;k++)out[k]=item[4+k];
            return true;
        }
        return false;
    }
#elif defined(AIOS_WIDE)
    static constexpr unsigned limit=5;
#else
    static constexpr unsigned limit=4;
#endif
    void setup(const filesystem::path& root,unsigned r){
        check(r<=limit,"draft route");
        route=r;
        if(!route)return;
#ifdef AIOS_POLICY
        if(route==6)return;
#ifdef AIOS_LEARNED
        if(route>=7){
            auto& h=route==7?arm:ane;
            if(!h){
                auto ts=batch::Clock::now();
                h=make_unique<Heads>(root/"learn",route==8);
                fprintf(stderr,"head init %u ms %.5f\n",route,batch::ms(ts,batch::Clock::now()));
            }
            return;
        }
#endif
#endif
        if(!net || bool(net->model)!=(route!=1)){
            net.reset();
            auto start=batch::Clock::now();
            loadArray(root/"tokens.bin",tokens);
            for(auto k:tokens)check(k<batch::vocab,"candidate id");
            net=make_unique<Ranker>(root,route!=1,route==4?@"aios-backoff":nil);
            fprintf(stderr,"rank prepare ms=%.4f\n",batch::ms(start,batch::Clock::now()));
        }
    }
    void propose(const unsigned char* data,const vector<unsigned>& prompt,batch::Tape* t,unsigned* dest){
        auto& q=net->x;
        // Four position-specific 256-element slices of the BF16 embedding.
        for(int pos=0;pos<4;pos++){
            int i=int(t->count)+pos-4;
            unsigned token=i>=0?t->output[i]:int(prompt.size())+i>=0?prompt[int(prompt.size())+i]:0;
            check(token<batch::vocab,"history id");
            for(int k=pos*256;k<(pos+1)*256;k++){
                uint16_t v;
                memcpy(&v,data+(token*1024+k)*2,2);
                q[k*64]=bit_cast<float>(unsigned(v)<<16)*32.f;
            }
        }
        net->evaluate();
        unsigned best=0;
        for(unsigned k=1;k<128;k++)if(net->y[64*k]>net->y[64*best])best=k;
        for(int j=0;j<3;j++)dest[j]=route==3?batch::vocab-1:tokens[best*3+j];
    }
};
