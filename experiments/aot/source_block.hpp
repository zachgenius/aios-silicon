// Original BF16 tensors, independent double-precision equations and state.
#include <bit>
#include <numeric>
using Vec=vector<double>;
struct SourceBlock {
    struct Blob {
        size_t bytes;
        const uint16_t* words;
        explicit Blob(const string& key) {
            int fd=open(("models/qwen4-original/block0/"+key).c_str(),O_RDONLY);
            struct stat st{};
            need(fd>=0 && !fstat(fd,&st) && st.st_size>0,"block tensor");
            bytes=st.st_size;
            words=(const uint16_t*)mmap(nullptr,bytes,PROT_READ,MAP_PRIVATE,fd,0);
            close(fd);
            need(words!=MAP_FAILED,"source map");
        }
        ~Blob(){munmap((void*)words,bytes);}
        double operator[](size_t i) const {
            need(i<bytes/2,"source bounds");
            return bit_cast<float>(uint32_t(words[i])<<16);
        }
    };
    map<string,Blob> source;
    const Blob& get(const string& key){return source.try_emplace(key,key).first->second;}
    Vec history=Vec(3*8192),state=Vec(4096*128);
    vector<unsigned> route;
    static double sig(double x){return 1/(1+exp(-x));}
    static double sw(double x){return x*sig(x);}

    Vec mat(const string& key,const Vec& x,unsigned rows,unsigned part=0) {
        const auto& w=get(key);
        Vec y(rows);
        for(unsigned i=0;i<rows;++i) {
            size_t off=(size_t(part)*rows+i)*x.size();
            for(unsigned j=0;j<x.size();++j) y[i]+=x[j]*w[off+j];
        }
        return y;
    }
    void norm(Vec& x,unsigned size,const string& name,bool add) {
        const auto& gain=get(name);
        for(unsigned j=0;j<x.size();j+=size) {
            double s=0;
            for(unsigned k=0;k<size;++k) s+=x[j+k]*x[j+k];
            double z=1/sqrt(s/size+1.e-6);
            for(unsigned k=0;k<size;++k) x[j+k]*=z*(gain[add?j+k:k]+(add?1:0));
        }
    }
    Vec mix(Vec x,const string& path,Vec& inject) {
        norm(x,2048,path+"hc_norm.weight",true);
        Vec low=mat(path+"input_mix_weight_down.weight",x,256);
        for(auto& a:low) a=sw(a/4);
        auto gates=mat(path+"input_mix_weight_up.weight",low,8192);
        Vec y(2048);
        for(unsigned j=0;j<x.size();++j) y[j%2048]+=x[j]*sig(gates[j])/4;
        inject=mat(path+"block_inject_weight.weight",x,4);
        for(auto& a:inject) a=2*sig(a/4);
        return y;
    }
    Vec attention(const Vec& x) {
        string p="linear_attn.";
        auto q=mat(p+"in_proj_qkv.weight",x,8192);
        auto a=mat(p+"in_proj_a.weight",x,32),b=mat(p+"in_proj_b.weight",x,32);
        auto z=mat(p+"in_proj_z.weight",x,4096);
        const auto& conv=get(p+"conv1d.weight");
        for(int i=0;i<8192;++i) {
            double v=q[i]*conv[i*4+3];
            for(int k=0;k<3;++k) v+=history[8192*k+i]*conv[i*4+k];
            history[i]=history[8192+i];history[8192+i]=history[16384+i];history[16384+i]=q[i];
            q[i]=sw(v);
        }
        for(int i=0;i<4096;i+=128) {
            double s=1e-6;
            for(int j=0;j<128;++j) s+=q[i+j]*q[i+j];
            for(int j=0;j<128;++j) q[i+j]/=sqrt(s);
        }
        auto& al=get(p+"A_log");
        auto& dt=get(p+"dt_bias");
        Vec y(4096);
        for(unsigned h=0;h<32;++h) {
            auto query=q.data()+(h/2)*128;
            auto key=query+2048;
            double decay=exp(-exp(al[h])*log1p(exp(a[h]+dt[h])));
            for(int k=0;k<128;++k) {
                int r=h*128+k;
                auto row=state.data()+r*128;
                double delta=q[4096+r];
                for(int j=0;j<128;++j) {row[j]*=decay;delta-=key[j]*row[j];}
                delta*=sig(b[h]);
                for(int j=0;j<128;++j) {row[j]+=key[j]*delta;y[r]+=row[j]*query[j];}
                y[r]/=sqrt(128.);
            }
        }
        norm(y,128,p+"norm.weight",false);
        for(int j=0;j<4096;++j) y[j]*=sig(z[j]);
        return mat(p+"out_proj.weight",y,2048);
    }
    Vec mlp(const Vec& x) {
        auto scores=mat("mlp.gate.weight",x,256);
        route.resize(256);
        iota(route.begin(),route.end(),0);
        stable_sort(route.begin(),route.end(),[&](auto a,auto b){return scores[a]>scores[b];});
        route.resize(8);
        double total=0;
        for(auto id:route) total+=exp(scores[id]-scores[route[0]]);
        auto gate=mat("mlp.shared_expert.gate_proj.weight",x,512);
        auto up=mat("mlp.shared_expert.up_proj.weight",x,512);
        for(int j=0;j<512;++j) gate[j]=sw(gate[j])*up[j];
        auto y=mat("mlp.shared_expert.down_proj.weight",gate,2048);
        double shared=sig(mat("mlp.shared_expert_gate.weight",x,1)[0]);
        for(auto& a:y) a*=shared;
        for(auto id:route) {
            auto pair=mat("mlp.experts.gate_up_proj",x,1024,id);
            for(int j=0;j<512;++j) pair[j]=sw(pair[j])*pair[512+j];
            pair.resize(512);
            auto value=mat("mlp.experts.down_proj",pair,2048,id);
            double mass=exp(scores[id]-scores[route[0]])/total;
            for(int j=0;j<2048;++j) y[j]+=value[j]*mass;
        }
        return y;
    }
    Vec step(Vec x) {
        Vec g;
        auto y=attention(mix(x,"attn_hyper_connection.",g));
        for(unsigned j=0;j<x.size();++j) x[j]+=g[j/2048]*y[j%2048];
        y=mlp(mix(x,"mlp_hyper_connection.",g));
        for(unsigned j=0;j<x.size();++j) x[j]+=g[j/2048]*y[j%2048];
        return x;
    }
};
