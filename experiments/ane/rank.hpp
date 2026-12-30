#pragma once
#include "runtime.hpp"
#include <filesystem>
#include <fstream>
using Keys=std::array<__fp16,128*1024>;
using Queries=std::array<__fp16,1024*64>;
using Rankings=std::array<__fp16,128*64>;

template<class T> static void loadArray(const std::filesystem::path& path,T& dst){
    std::ifstream f(path,std::ios::binary);
    require(bool(f.read(reinterpret_cast<char*>(dst.data()),sizeof dst)) && f.peek()==EOF,@"rank input");
}

struct Ranker {
    Keys keys;
    Queries x{};
    Rankings y{};
    id model=nil,request=nil;
    std::unique_ptr<Surface<Queries>> input;
    std::unique_ptr<Surface<Rankings>> output;
    explicit Ranker(const std::filesystem::path& root,bool ane,NSString* tag=nil){
        loadArray(root/"keys.bin",keys);
        if(!ane)return;
        require(getenv("WITH_ANE") && std::string(getenv("WITH_ANE"))=="1",@"opt in");
        model=prepare(keys,[NSString stringWithUTF8String:(root/"ffn.mil").c_str()],tag);
        input=std::make_unique<Surface<Queries>>();
        output=std::make_unique<Surface<Rankings>>();
        request=[NSClassFromString(@"_ANERequest") requestWithInputs:@[input->wrapper] inputIndices:@[@0]
                outputs:@[output->wrapper] outputIndices:@[@0] weightsBuffer:nil perfStats:nil procedureIndex:@0];
        require(request,@"rank request");
    }
    void evaluate(){
        if(model){
            input->transfer(x,false);
            NSError* e=nil;
            BOOL ok=[model evaluateWithQoS:QOS_CLASS_DEFAULT options:@{} request:request error:&e];
            require(ok,@"ranking",e);
            output->transfer(y,true);
        }else{ // Single-query CPU control. Only column zero is consumed.
            for(unsigned i=0;i<128;i++){
                float sum=0;
                for(unsigned j=0;j<1024;j++)sum+=float(keys[1024*i+j])*float(x[j*64]);
                y[64*i]=sum;
            }
        }
        for(auto v:y)require(std::isfinite(float(v)),@"rank score");
    }
    ~Ranker(){
        if(!model)return;
        NSError* e=nil;
        BOOL ok=[model unloadWithQoS:QOS_CLASS_DEFAULT error:&e];
        require(ok,@"unload ranker",e);
    }
};
