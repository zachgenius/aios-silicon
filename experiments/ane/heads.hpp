#pragma once
#include "rank.hpp"
#include <arm_neon.h>

// Three positions predicted jointly from the normalized target vector which
// produced the last committed token. No recurrent state crosses a request.
struct Heads {
#ifdef AIOS_TWO
    static constexpr unsigned horizons=1;
#else
    static constexpr unsigned horizons=3;
#endif
    static constexpr unsigned vocab=512,features=1024,channels=vocab*horizons;
    using Matrix=std::array<__fp16,channels*features>;
    using Output=std::array<__fp16,channels*64>;
    std::array<float,features*2> transform;
    std::array<unsigned,vocab> ids;
    Queries x{};
    Output y{};
    id model=nil,req=nil;
    std::unique_ptr<Surface<Queries>> input;
    std::unique_ptr<Surface<Output>> output;
    std::unique_ptr<Matrix> w=std::make_unique<Matrix>();
    std::vector<float> cpu;
    explicit Heads(const std::filesystem::path& root,bool ane){
        loadArray(root/"transform.bin",transform);
        loadArray(root/"vocab.bin",ids);
        loadArray(root/"heads.bin",*w);
        for(auto i:ids)require(i<151936,@"token range");
        for(auto a:transform)require(std::isfinite(a),@"transform");
        for(auto a:*w)require(std::isfinite(float(a)),@"weight");
        if(!ane){
            cpu.assign(w->begin(),w->end());
            return;
        }
        require(getenv("WITH_ANE") && std::string(getenv("WITH_ANE"))=="1",@"private opt in");
        model=prepare(*w,[NSString stringWithUTF8String:(root/"ffn.mil").c_str()]);
        input=std::make_unique<Surface<Queries>>();
        output=std::make_unique<Surface<Output>>();
        req=[NSClassFromString(@"_ANERequest") requestWithInputs:@[input->wrapper] inputIndices:@[@0]
             outputs:@[output->wrapper] outputIndices:@[@0] weightsBuffer:nil perfStats:nil procedureIndex:@0];
        require(req,@"heads request");
    }
    void evaluate(){
        input->transfer(x,false);
        NSError* err=nil;
        BOOL ok=[model evaluateWithQoS:QOS_CLASS_DEFAULT options:@{} request:req error:&err];
        require(ok,@"heads evaluate",err);
        output->transfer(y,true);
    }
    // Same FP16 features and parameters for the NEON control.
    void predict(const float* state,unsigned* out,float* scores=nullptr){
        std::array<float,features> in;
        for(unsigned j=0;j<features;j++){
            x[j*64]=state[j]*transform[j]-transform[j+features];
            in[j]=x[j*64];
            require(std::isfinite(in[j]),@"feature");
        }
        if(model)evaluate();
        else for(unsigned i=0;i<channels;i++){
            auto a=vdupq_n_f32(0),b=a,c=a,d=a;
            auto row=cpu.data()+i*features;
            for(unsigned j=0;j<features;j+=16){
                a=vfmaq_f32(a,vld1q_f32(row+j),vld1q_f32(in.data()+j));
                b=vfmaq_f32(b,vld1q_f32(row+j+4),vld1q_f32(in.data()+j+4));
                c=vfmaq_f32(c,vld1q_f32(row+j+8),vld1q_f32(in.data()+j+8));
                d=vfmaq_f32(d,vld1q_f32(row+j+12),vld1q_f32(in.data()+j+12));
            }
            y[i*64]=vaddvq_f32((a+b)+(c+d));
        }
        for(unsigned j=0;j<horizons;j++){
            float best=-INFINITY;
            for(unsigned i=0;i<vocab;i++){
                unsigned k=j*vocab+i;
                float value=y[k*64];
                require(std::isfinite(value),@"score");
                if(scores)scores[k]=value;
                if(value>best){best=value;out[j]=ids[i];}
            }
        }
    }
    ~Heads(){
        if(!model)return;
        NSError* e=nil;
        BOOL ok=[model unloadWithQoS:QOS_CLASS_DEFAULT error:&e];
        require(ok,@"unload heads",e);
    }
};
