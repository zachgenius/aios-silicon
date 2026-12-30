#pragma once
#include "metal.hpp"
#include "cpu.hpp"
#include "tokenizer.hpp"
#include <fstream>
#include <iostream>

namespace study {
using namespace qgpu;
static_assert(packed);
inline constexpr auto original="models/qwen3/model.safetensors";
inline constexpr auto tokenizer="models/qwen3/tokenizer.json";
inline constexpr auto cases="experiments/qwen/layer_cases.tsv";

inline NSData* low() {
    return verified("build/qwen-q4/weights.q4",372621312,
                    "f43b5badb09ee0c75138f35e5531f7d9ae6f6f5f94d6848a312f38431d453b63");
}
inline NSData* high() {
    return verified("build/qwen-q8/weights.q8",670613504,
                    "47825b20fa2dbb1d5644545dcd844c73efe3c453219b5f20b874430b7cdba21d");
}
struct Example {
    std::string name;
    Tokens prompt;
};

template<class Accept>
inline std::vector<Example> readSplit(const qtext::Tokenizer& tok,const char* path,
                                      size_t count,Accept accept) {
    std::ifstream input(path);
    std::vector<Example> result;
    std::string line;
    while (std::getline(input,line)) {
        auto a=line.find('\t'),b=line.find('\t',a+1);
        require(a!=std::string::npos && b!=std::string::npos,"malformed fixture");
        auto name=line.substr(0,a),mode=line.substr(a+1,b-a-1),text=line.substr(b+1);
        if (!accept(name)) continue;
        require(mode=="raw" || mode=="chat","unsupported mode");
        auto newline=text.find("\\n");
        if (newline!=std::string::npos) text.replace(newline,2,"\n");
        auto ids=tok.encode(text,mode=="chat");
        admit(ids,4);
        result.push_back({name,ids});
    }
    require(result.size()==count,"incomplete fixture split");
    return result;
}

inline std::vector<Example> readCases(const qtext::Tokenizer& tok,bool training) {
    return readSplit(tok,cases,training ? 8 : 24,
                     [=](const auto& name){return name.starts_with("cal")==training;});
}

inline double squared(const float* ref,const float* other,unsigned count) {
    double norm=0,error=0;
    for (unsigned j=0;j<count;++j) {
        double x=ref[j],delta=x-other[j];
        norm+=x*x;
        error+=delta*delta;
    }
    require(norm>0 && std::isfinite(norm) && std::isfinite(error),"invalid vector");
    return error/norm;
}
inline void verifyCheckpoint() {
    verified(original,1503300328,compiled::original);
    verified(tokenizer,11422654,compiled::tokens);
}
inline void verifyInputs() {
    verifyCheckpoint();
    verified(cases,1066,"ea3717a85e7aec8176d7fc4f09ef39c8f061e4ee19096f38581f455ba2d92065");
}
}
