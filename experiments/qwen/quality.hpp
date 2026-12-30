#pragma once
#include "layer_study.hpp"
namespace study {
inline constexpr unsigned cap=4;

struct Target {
    Example ex;
    Tokens ids;
    std::vector<std::vector<float>> logits;
    bool arithmetic() const {
        return ex.name.starts_with("add") || ex.name.starts_with("sub") ||
               ex.name.starts_with("mul") || ex.name.starts_with("div");
    }
};

inline unsigned top(const std::vector<float>& v) {
    require(v.size()==V,"incomplete logits");
    auto id=unsigned(std::max_element(v.begin(),v.end())-v.begin());
    require(id<151669,"undefined selection");
    return id;
}

inline void prefill(qref::CPU& cpu,const Tokens& prompt) {
    admit(prompt,cap);
    cpu.reset();
    for (size_t i=0;i+1<prompt.size();++i) cpu.step(prompt[i],nullptr,nullptr,false);
}

inline void answer(const char* model,const Target& t,const Tokens& ids,const qtext::Tokenizer& tok) {
    require(ids.size()==cap || eos(ids.back()),"unfinished branch");
    printf("answer,%s,%s,%s,",model,t.ex.name.c_str(),eos(ids.back())?"eos":"length");
    for (unsigned char c:tok.decode(ids)) printf("%02x",unsigned(c));
    for (auto id:ids) printf(",%u",id);
    puts("");
}

inline std::vector<Target> reference(const qtext::Tokenizer& tok,const std::vector<Example>& examples,unsigned limit=cap) {
    qref::CPU bf(original);
    std::vector<Target> all;
    for (const auto& ex:examples) {
        Target t{ex,{},{}};
        prefill(bf,ex.prompt);
        unsigned id=ex.prompt.back();
        for (unsigned j=0;j<limit;++j) {
            t.logits.push_back(bf.step(id));
            id=top(t.logits.back());
            t.ids.push_back(id);
            if (eos(id)) break;
        }
        printf("history,%s,%zu,%zu",ex.name.c_str(),ex.prompt.size(),t.ids.size());
        for (auto v:ex.prompt) printf(",%u",v);
        for (auto v:t.ids) printf(",%u",v);
        puts("");
        if (t.arithmetic()) answer("bf16",t,t.ids,tok);
        all.push_back(std::move(t));
        fflush(stdout);
    }
    return all;
}

inline void replay(const char* name,qref::CPU& cpu,const std::vector<Target>& all,const qtext::Tokenizer& tok) {
    unsigned hits=0,count=0,complete=0;
    double error=0;
    for (const auto& t:all) {
        prefill(cpu,t.ex.prompt);
        bool shared=true;
        unsigned id=t.ex.prompt.back();
        Tokens greedy;
        for (size_t j=0;j<t.ids.size();++j) {
            auto v=cpu.step(id);
            unsigned guess=top(v);
            double rel=std::sqrt(squared(t.logits[j].data(),v.data(),V));
            printf("paired,%s,%s,%zu,%u,%u,%.17g\n",name,t.ex.name.c_str(),j,t.ids[j],guess,rel);
            if (t.arithmetic() && shared) {
                greedy.push_back(guess);
                if (guess!=t.ids[j] && !eos(guess) && greedy.size()<cap) {
                    // Deep-copy the cache only at the first different ID. The main
                    // stream continues on BF16 IDs even if this branch stops early.
                    auto branch=cpu;
                    while (greedy.size()<cap && !eos(greedy.back()))
                        greedy.push_back(top(branch.step(greedy.back())));
                }
            }
            id=t.ids[j];
            shared&=guess==id;
            hits+=guess==id;
            ++count;
            error+=rel;
        }
        if (t.arithmetic()) answer(name,t,greedy,tok);
        complete+=shared;
        fflush(stdout);
    }
    printf("quality,%s,%u,%u,%u,%.17g\n",name,hits,count,complete,error/count);
    fflush(stdout);
}
}
