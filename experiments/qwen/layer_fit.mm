// Estimate complete block errors without propagating drift from preceding layers.
#include "layer_study.hpp"
using namespace study;

static void fit() {
    verifyInputs();
    qtext::Tokenizer tok(tokenizer);
    auto examples=readCases(tok,true);
    std::vector<qref::CPU::Residuals> reference;
    {
        qref::CPU bf(original);
        for (const auto& ex:examples) {
            bf.reset();
            printf("calibration,%s,%zu",ex.name.c_str(),ex.prompt.size());
            for (auto id:ex.prompt) {
                printf(",%u",id);
                bf.step(id,nullptr,nullptr,false,nullptr,&reference.emplace_back());
            }
            puts("");
        }
    }
    auto q4=low(),q8=high();
    for (unsigned mask=0;mask<=30;mask+=2) {
        qref::CPU variant(q4,mask,q8);
        double score[L]={};
        size_t index=0;
        for (const auto& ex:examples) {
            variant.reset();
            double sum[L]={};
            for (auto id:ex.prompt) {
                const auto& target=reference.at(index++);
                variant.step(id,nullptr,nullptr,false,&target);
                for (unsigned l=0;l<L;++l)
                    sum[l]+=squared(target.x[l+1],variant.layer(l),D);
            }
            for (unsigned l=0;l<L;++l) score[l]+=sum[l]/ex.prompt.size();
        }
        require(index==reference.size(),"calibration length drift");
        for (unsigned l=0;l<L;++l)
            printf("cost,%u,%u,%.17g\n",l,mask,score[l]/examples.size());
        fflush(stdout);
    }
    printf("E31 calibration cases=%zu positions=%zu blocks=28 choices=16\n",examples.size(),reference.size());
}
int main() {
    @autoreleasepool {
        try { fit(); }
        catch (const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; }
    }
}
