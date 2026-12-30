#pragma once
#include "quality.hpp"

namespace study {
using Policy=qref::CPU::Policy;
inline constexpr auto prompts="experiments/qwen/sensitivity.tsv";
inline constexpr auto e30hash="e6d7009ab590fd4903fe63cb92373364f2dc1001c6a23cc1f87f77c148962f42";
inline constexpr auto e31hash="6c8282e7533f9aeccc19eca7de541c73d798e4ed2e270a880ec38575f7021849";

inline std::vector<Target> targets(const qtext::Tokenizer& tok,std::string split) {
    verified(prompts,1330,"0c800573262039ae5ec2a31333e0463f1e6f31259870f68b862fcf72c7d65b16");
    auto examples=readSplit(tok,prompts,split=="held" ? 28 : 8,[&](const auto& key) {
        if (split=="held") return !key.starts_with("probe") && !key.starts_with("rank");
        return key.starts_with(split);
    });
    return reference(tok,examples,split=="probe" ? 3 : 4);
}

inline Policy readPolicy(std::istream& file) {
    Policy policy;
    for (unsigned i=0;i<L;i+=2) {
        unsigned a,b;
        require(bool(file>>a>>b),"missing masks");
        require((a==6 && b==6) || (a==8 && b==8) || (a==18 && b==20) || (a==20 && b==18),
                "invalid E32 pair");
        policy[i]=a;
        policy[i+1]=b;
    }
    return policy;
}

inline void logPlan(const char* name,const Policy& masks) {
    printf("plan,%s",name);
    for (auto m:masks) printf(",%u",m);
    puts("");
}
}
