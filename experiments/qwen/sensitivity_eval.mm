#include "sensitivity.hpp"
#include <set>
using namespace study;
using Panel=std::vector<Target>;

static void controls(const Panel& all,const qtext::Tokenizer& tok) {
    @autoreleasepool {
        auto image=verified("build/qwen-mixed/weights.mix",460701696,e30hash);
        qref::CPU cpu(image,6,nil);
        replay("e30",cpu,all,tok);
    }
    @autoreleasepool {
        auto file=verified("experiments/qwen/layers.json",99,
                           "4b0ef9586e0125969d67a23293e60831122bfd2c2ef713acd2551fc6432bb3ea");
        NSArray* array=[NSJSONSerialization JSONObjectWithData:file options:0 error:nil];
        require(array.count==L,"E31 masks");
        Policy masks;
        for (unsigned l=0;l<L;++l) masks[l]=[array[l] unsignedIntValue];
        auto image=verified("build/qwen-layers/weights.layers",460701696,e31hash);
        qref::CPU cpu(image,0,nil,false,&masks);
        replay("e31",cpu,all,tok);
    }
}

#ifndef AIOS_SENSITIVITY
static void rankPlans(const Panel& all,const qtext::Tokenizer& tok) {
    controls(all,tok);
    auto q4=low(),q8=high();
    std::ifstream input("build/sensitivity-proposals.txt");
    std::set<Policy> unique;
    std::string name;
    while (input>>name) {
        auto plan=readPolicy(input);
        require(unique.insert(plan).second && unique.size()<=4,"duplicate or extra proposal");
        logPlan(name.c_str(),plan);
        qref::CPU cpu(q4,0,q8,false,&plan);
        replay(name.c_str(),cpu,all,tok);
    }
    require(input.eof() && unique.size()>=2,"missing proposals");
    printf("E32 rank PASS proposals=%zu cases=%zu\n",unique.size(),all.size());
}
#else
static_assert(blocks::layered && compiled::bytes==460701696);

static NSData* deployed() {
    return verified(std::string("build/qwen-sensitivity/")+compiled::weightFile,compiled::bytes,compiled::sha);
}

static void parity(const Panel& all) {
    Policy policy;
    for (unsigned i=0;i<L;++i) policy[i]=blocks::binding(i).mask;
    logPlan("e32",policy);
    qref::CPU routed(low(),0,high(),false,&policy),image(deployed());
    unsigned checked=0;
    for (const auto& t:all) {
        prefill(routed,t.ex.prompt);
        prefill(image,t.ex.prompt);
        unsigned id=t.ex.prompt.back();
        for (size_t j=0;j<t.ids.size();++j) {
            auto a=routed.step(id),b=image.step(id);
            require(a.size()==V && b.size()==V && !memcmp(a.data(),b.data(),V*sizeof(float)),
                    "deployed logits differ from virtual policy");
            printf("parity,%s,%zu,%u,%.17g\n",t.ex.name.c_str(),j,top(b),
                   std::sqrt(squared(t.logits[j].data(),b.data(),V)));
            ++checked;
            id=t.ids[j];
        }
    }
    printf("E32 parity PASS decisions=%u sha256=%s\n",checked,compiled::sha);
}

static void validate(const Panel& all,const qtext::Tokenizer& tok) {
    @autoreleasepool {
        qref::CPU cpu(low(),0,nil);
        replay("q4",cpu,all,tok);
    }
    controls(all,tok);
    @autoreleasepool {
        qref::CPU cpu(deployed());
        printf("E32 held bytes=%zu sha256=%s\n",compiled::bytes,compiled::sha);
        replay("e32",cpu,all,tok);
    }
    @autoreleasepool {
        qref::CPU cpu(high(),31,nil);
        replay("q8",cpu,all,tok);
    }
    puts("E32 held PASS cases=28 arithmetic=12 cap=4");
}
#endif

static void run(std::string mode) {
    verifyCheckpoint();
    qtext::Tokenizer tok(tokenizer);
    Panel all;
#ifndef AIOS_SENSITIVITY
    require(mode=="rank","expected rank");
    @autoreleasepool { all=targets(tok,"rank"); }
    rankPlans(all,tok);
#else
    require(mode=="parity" || mode=="held","expected parity or held");
    @autoreleasepool { all=targets(tok,mode=="held" ? "held" : "rank"); }
    if (mode=="parity") parity(all);
    else validate(all,tok);
#endif
}

int main(int argc,char** argv) {
    @autoreleasepool {
        try { run(argc==2 ? argv[1] : ""); }
        catch (const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; }
    }
}
