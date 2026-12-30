// E30 CPU-only paired fidelity study. Every candidate consumes original BF16 IDs.
#include "metal.hpp"
#include "cpu.hpp"
#include "tokenizer.hpp"
#include <bit>
#include <cstdio>
#include <memory>

using namespace qgpu;
static_assert(packed);
constexpr size_t weights[]={V*D,L*4096*D,L*D*2048,L*6144*D,L*D*3072};
static size_t promoted(unsigned mask) {
    size_t n=0;
    for (unsigned i=0;i<5;++i) if (mask&(1u<<i)) n+=weights[i];
    return n;
}
static unsigned best(const std::vector<float>& v) {
    return unsigned(std::max_element(v.begin(),v.end())-v.begin());
}
static double relative(const std::vector<float>& ref,const std::vector<float>& v) {
    double norm=0,err=0;
    require(v.size()==V && ref.size()==V,"incomplete logits");
    for (unsigned i=0;i<V;++i) {
        double x=ref[i],d=x-v[i];
        norm+=x*x;
        err+=d*d;
    }
    require(norm>0 && std::isfinite(norm) && std::isfinite(err),"invalid logits");
    return std::sqrt(err/norm);
}

struct Case {
    const char* name;
    Tokens history;
    size_t prompt;
    std::vector<std::vector<float>> target;
};

static void study() {
    using namespace qref::blocks;
    constexpr bool held=mixed;
    auto q4=verified("build/qwen-q4/weights.q4",372621312,"f43b5badb09ee0c75138f35e5531f7d9ae6f6f5f94d6848a312f38431d453b63");
    auto q8=verified("build/qwen-q8/weights.q8",670613504,"47825b20fa2dbb1d5644545dcd844c73efe3c453219b5f20b874430b7cdba21d");
    auto image=held ? verified(std::string("build/qwen-mixed/")+compiled::weightFile,compiled::bytes,compiled::sha) : nil;
    constexpr auto original="models/qwen3/model.safetensors",path="models/qwen3/tokenizer.json";
    verified(original,1503300328,compiled::original);
    verified(path,11422654,compiled::tokens);
    qtext::Tokenizer tok(path);
    qref::CPU bf(original);
    std::vector<Case> cases;
    auto add=[&](const char* name,const char* text,bool chat=false) {
        unsigned limit=chat ? 16 : 4;
        auto ids=tok.encode(text,chat);
        admit(ids,limit);
        Case c{name,ids,ids.size(),{}};
        bf.reset();
        for (size_t i=0;i+1<c.prompt;++i) bf.step(ids[i],nullptr,nullptr,false);
        for (unsigned j=0;j<limit;++j) {
            c.target.push_back(bf.step(c.history.back()));
            unsigned next=best(c.target.back());
            c.history.push_back(next);
            if (eos(next)) break;
        }
        printf("prefix,%s,%zu,%zu",name,c.prompt,c.target.size());
        for (auto id:c.history) printf(",%u",id);
        puts("");
        cases.push_back(std::move(c));
    };
    if (held) {
        add("japan","The capital of Japan is");
        add("opposite","The opposite of hot is");
        add("water","Water freezes at");
        add("primes","The first three prime numbers are");
        add("story","Once upon a time");
        add("sum","The sum of 7 and 5 is");
    } else {
        add("france","The capital of France is");
        add("chat","What is 2 + 2? Answer with one digit.",true);
    }
    for (unsigned m=0;m<=31;++m) {
        if (m!=0 && m!=31 && (held ? m!=mask : std::popcount(m)>2 || 2*promoted(m)>promoted(31))) continue;
        qref::CPU routed(q4,m,q8);
        std::unique_ptr<qref::CPU> deployed;
        if (held && m==mask) {
            require(q4.length+promoted(m)/2==compiled::bytes,"mixed image size");
            deployed=std::make_unique<qref::CPU>(image);
        }
        unsigned hits=0,total=0,full=0;
        double sum=0;
        for (auto& c:cases) {
            routed.reset();
            if (deployed) deployed->reset();
            bool match=true;
            for (size_t i=0;i+1<c.history.size();++i) {
                bool score=i+1>=c.prompt;
                auto v=routed.step(c.history[i],nullptr,nullptr,score);
                if (deployed) {
                    auto w=deployed->step(c.history[i],nullptr,nullptr,score);
                    if (score) require(w.size()==V && !memcmp(v.data(),w.data(),V*sizeof(float)),"virtual/deployed mismatch");
                }
                if (!score) continue;
                size_t j=i+1-c.prompt;
                unsigned pred=best(v),ref=c.history[i+1];
                double err=relative(c.target[j],v);
                printf("mix,%s,%u,%zu,%u,%u,%.17g\n",c.name,m,j,ref,pred,err);
                match&=pred==ref;
                hits+=pred==ref;
                ++total;
                sum+=err;
            }
            full+=match;
        }
        printf("score,%u,%zu,%zu,%u,%u,%u,%.17g,%s\n",m,promoted(m),q4.length+promoted(m)/2,
               hits,total,full,sum/total,deployed ? "identical" : "virtual");
        fflush(stdout);
    }
    printf("E30 PASS stage=%s cases=%zu\n",held ? "held" : "screen",cases.size());
}

int main() {
    @autoreleasepool {
        try { study(); }
        catch (const std::exception& e) { fprintf(stderr,"%s\n",e.what()); return 1; }
    }
}
