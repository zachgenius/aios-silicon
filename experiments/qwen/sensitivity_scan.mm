// E32. Evaluate a single equal-size substitution in the full causal model.
#include <memory>
#include "sensitivity.hpp"
using namespace study;

struct Cache {
    std::vector<qref::CPU::Residuals> boundaries;
    std::vector<std::vector<float>> logits;
};

static void score(const char* name,const Policy& plan,NSData* q4,NSData* q8,
                  const std::vector<Target>& all,Cache& base,unsigned first,bool control,bool checkFull) {
    logPlan(name,plan);
    for (unsigned i=0;i<first;++i) require(plan[i]==6,"changed prefix");
    qref::CPU cpu(q4,0,q8,false,&plan);
    std::unique_ptr<qref::CPU> full;
    if (checkFull) full=std::make_unique<qref::CPU>(q4,0,q8,false,&plan);
    size_t position=0,decision=0;
    unsigned matches=0;
    double error=0,shift=0;
    for (const auto& t:all) {
        cpu.reset();
        if (full) full->reset();
        size_t p=t.ex.prompt.size();
        for (size_t i=0;i<p+t.ids.size()-1;++i,++position) {
            unsigned id=i<p ? t.ex.prompt[i] : t.ids[i-p];
            bool head=i+1>=p;
            auto save=control ? &base.boundaries.emplace_back() : nullptr;
            auto prefix=first ? base.boundaries.at(position).x[first] : nullptr;
            auto v=cpu.step(id,nullptr,nullptr,head,nullptr,save,first,prefix);
            if (full) {
                auto w=full->step(id,nullptr,nullptr,head);
                if (head) require(v.size()==V && w.size()==V && !memcmp(w.data(),v.data(),V*sizeof(float)),
                                  "prefix reuse changed logits");
            }
            if (!head) continue;
            size_t j=i+1-p;
            if (control) base.logits.push_back(v);
            const auto& original=t.logits.at(j);
            const auto& baseline=base.logits.at(decision++);
            double energy=0,movement=0;
            for (size_t k=0;k<V;++k) {
                double x=original[k],d=double(v[k])-baseline[k];
                energy+=x*x;
                movement+=d*d;
            }
            double rel=std::sqrt(squared(original.data(),v.data(),V));
            double drift=std::sqrt(movement/energy);
            auto pred=top(v);
            printf("sense,%s,%s,%zu,%u,%u,%.17g,%.17g\n",name,t.ex.name.c_str(),j,t.ids[j],pred,rel,drift);
            matches+=pred==t.ids[j];
            error+=rel;
            shift+=drift;
        }
    }
    require(position==base.boundaries.size() && decision==base.logits.size(),"inconsistent scan");
    printf("swap,%s,%u,%zu,%.17g,%.17g,%u\n",name,matches,decision,error/decision,shift/decision,unsigned(checkFull));
    fflush(stdout);
}

static void scan() {
    verifyCheckpoint();
    qtext::Tokenizer tok(tokenizer);
    std::vector<Target> all;
    @autoreleasepool { all=targets(tok,"probe"); }
    auto q4=low(),q8=high();
    Policy baseline;
    baseline.fill(6);
    Cache cache;
    score("e30",baseline,q4,q8,all,cache,0,true,false);
    constexpr unsigned swaps[][2]={{8,8},{18,20},{20,18}};
    for (unsigned pair=0;pair<14;++pair) {
        for (unsigned kind=0;kind<3;++kind) {
            auto plan=baseline;
            plan[2*pair]=swaps[kind][0];
            plan[2*pair+1]=swaps[kind][1];
            auto key="p"+std::to_string(pair)+"v"+std::to_string(kind);
            score(key.c_str(),plan,q4,q8,all,cache,2*pair,false,
                  (pair==7 && kind==1) || (pair==13 && kind==2));
        }
    }
    puts("E32 scan PASS swaps=42 crosschecks=2");
}
int main() {
    @autoreleasepool {
        try { scan(); }
        catch (const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; }
    }
}
