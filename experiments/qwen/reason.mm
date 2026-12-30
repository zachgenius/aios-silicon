#include "metal.hpp"
#include "cpu.hpp"
#include "tokenizer.hpp"
#include <array>
#include <fstream>
#include <sstream>
#include <iostream>

namespace qgpu {
struct Task {
    unsigned a[5],target;
    std::string prompt() const {
        std::string s="Pick a subset of [";
        for (unsigned i=0;i<5;++i) s+=(i?",":"")+std::to_string(a[i]);
        return s+"] summing to "+std::to_string(target)+
            ". Reply with exactly five bits in order, 1 to take and 0 to skip. Only the bits.";
    }
};

static std::vector<Task> tasks(const char* path) {
    std::ifstream file(path);
    std::vector<Task> all;
    std::string line;
    while (std::getline(file,line)) {
        Task t{};
        std::istringstream row(line);
        for (unsigned& x:t.a) require(bool(row>>x) && x>0 && x<=99,"bad operand");
        std::string extra;
        require(bool(row>>t.target) && t.target<=495 && !(row>>extra),"bad target");
        all.push_back(t);
        std::reverse(t.a,t.a+5);
        all.push_back(t);
    }
    require(all.size()==24,"missing or extra cases");
    return all;
}

#include "reason.hpp"
#include "reserve.hpp"
#include "exact.hpp"

inline unsigned number(const char* s,unsigned lo,unsigned hi) {
    unsigned n=0;
    require(*s,"empty integer");
    for (;*s;++s) {
        require(*s>='0' && *s<='9',"expected an unsigned integer");
        n=n*10+unsigned(*s-'0');
        require(n<=hi,"integer above allowed range");
    }
    require(n>=lo,"integer below allowed range");
    return n;
}

inline void solution(const Task& task,unsigned node,unsigned visits,unsigned leaves,unsigned steps) {
    std::string bits;
    if (node) {
        require(node>=32 && node<64,"invalid leaf");
        unsigned sum=0;
        for (unsigned i=0;i<5;++i) {
            unsigned bit=(node>>(4-i))&1;
            bits+=char('0'+bit);
            sum+=task.a[i]*bit;
        }
        require(sum==task.target,"answer verification failed");
    }
    printf("answer=%s verified=%u visits=%u leaves=%u forwards=%u\n",
           node?bits.c_str():"none",unsigned(node!=0),visits,leaves,steps);
}

inline void smoke(Metal& gpu,const qtext::Tokenizer& tok) {
    auto p=tok.encode("The capital of France is",false);
    Tokens expected=packed?Tokens{12095,11,323,279}:Tokens{12095,13,576,6722};
    auto before=gpu.autonomous(p,4);
    require(before.output==expected && before.submissions==1 && before.waits==1,"ordinary precheck");
    Task t{{7,4,12,10,5},15};
    auto ids=tok.encode(t.prompt(),true);
    Search limited(gpu,true);
    auto result=limited.run(t,ids,62,5);
    require(result.stop==1 && result.node==35,"wrong search result");
    auto after=gpu.autonomous(p,4);
    require(after.output==expected && after.submissions==1 && after.waits==1,"ordinary recovery");
    gpu.testImmediateEOS(151643);
    gpu.testImmediateEOS(151645);
    printf("smoke,35,%u,%u,2\n",result.visits,result.work(ids.size()));
}

static void freeAnswer(Metal& gpu,const qtext::Tokenizer& tok,unsigned index,const Tokens& p,unsigned cap) {
    auto stats=gpu.autonomous(p,cap);
    require(stats.submissions==1 && stats.waits==1 &&
            stats.steps==p.size()+stats.output.size()-1,"bad greedy accounting");
    printf("free,%u,%zu,%u,%u,%u,%s,",index,p.size(),stats.steps,stats.submissions,stats.waits,
           eos(stats.output.back())?"eos":"length");
    for (unsigned char c:tok.decode(stats.output)) printf("%02x",unsigned(c));
    for (auto id:stats.output) printf(",%u",id);
    puts("");
}
}
using namespace qgpu;
int main(int argc,char** argv) {
    @autoreleasepool {
        try {
            if (argc>=2 && std::string(argv[1])=="exact") {
                require(argc==8,"exact TARGET A B C D E");
                Task t{};
                t.target=number(argv[2],0,495);
                for (unsigned i=0;i<5;++i) t.a[i]=number(argv[3+i],1,99);
                std::vector<Query> queries{{t,0}};
                exact(queries);
                auto word=queries.front().matches;
                printf("count=%d matches=%08x",std::popcount(word),word);
                for (unsigned i=0;i<32;++i) if ((word>>i)&1) {
                    putchar(' ');
                    for (int j=4;j>=0;--j) putchar('0'+((i>>j)&1));
                }
                puts("");
                return 0;
            }
            bool custom=argc>1 && std::string(argv[1])=="solve";
            require(argc==(custom?10:2),"solve POLICY VISITS TARGET A B C D E");
            std::string stage=argv[1];
            Task task{};
            unsigned cap=0,levels=0;
            if (custom) {
                std::string mode=argv[2];
                cap=number(argv[3],1,62);
                task.target=number(argv[4],0,495);
                for (unsigned i=0;i<5;++i) task.a[i]=number(argv[5+i],1,99);
                if (mode=="neural" || mode=="hybrid") levels=mode=="neural"?5:2;
                else {
                    std::array<std::string,4> policies{"symbolic","reserve","pruned","both"};
                    auto it=std::find(policies.begin(),policies.end(),mode);
                    require(it!=policies.end(),"expected neural, hybrid, symbolic, reserve, pruned or both");
                    auto result=BudgetRunner().solve(task,cap,unsigned(it-policies.begin()));
                    solution(task,result.answer,result.used,result.leaves,0);
                    return 0;
                }
            } else require(stage.starts_with("mixed-")==packed,"wrong image for stage");
            if (stage=="exact-study") { exactStudy(); return 0; }
            if (stage=="budget") {
                budgetStudy();
                return 0;
            }
            std::string image=packed?"build/qwen-mixed":"build/qwen";
            std::string path=image+"/tokenizer.json";
            verified(path,11422654,compiled::tokens);
            qtext::Tokenizer tok(path);
            require(tok.encode("0",false)==Tokens{15} && tok.encode("1",false)==Tokens{16},
                    "invalid bit vocabulary");
            Metal gpu(image);
            if (custom) {
                auto ids=tok.encode(task.prompt(),true);
                auto result=Search(gpu,true).run(task,ids,cap,levels);
                solution(task,result.stop==1?result.node:0,result.visits,result.leaves,result.work(ids.size()));
                return 0;
            }
            printf("study,%s,%zu,%s\n",stage.c_str(),compiled::bytes,compiled::sha);
            if (stage=="smoke" || stage=="mixed-smoke") {
                smoke(gpu,tok);
                puts("reason PASS");
                return 0;
            }
            if (stage=="audit" || stage=="mixed-audit") {
                Search search(gpu);
                auditTree(search,tok,image);
                puts("reason PASS");
                return 0;
            }
            bool narrow=stage=="bits" || stage=="mixed-bits";
            if (narrow || stage=="mixed-panel") stage="panel";
            require(stage=="free" || stage=="long" || stage=="panel","unknown stage");
            auto all=tasks("experiments/qwen/subsets.txt");
            Search search(gpu,narrow);
            for (unsigned i=0;i<all.size();++i) {
                auto p=tok.encode(all[i].prompt(),true);
                if (stage=="panel") {
                    admit(p,5);
                    for (unsigned levels:{0u,5u,2u}) {
                        auto state=search.run(all[i],p,16,levels);
                        report(i,p.size(),state);
                        if (!i) for (unsigned cap:{5u,9u}) {
                            auto cut=search.run(all[i],p,cap,levels);
                            require(cut.visits==std::min(state.visits,cap) &&
                                    cut.stop==(state.visits<=cap?state.stop:2u) &&
                                    !std::memcmp(state.events,cut.events,cut.visits*sizeof(Visit)),
                                    "short search changed prefix");
                        }
                    }
                } else {
                    freeAnswer(gpu,tok,i,p,stage=="long"?64:24);
                    if (stage=="long" && i==3) break;
                }
                fflush(stdout);
            }
            puts("reason PASS");
        } catch (const std::exception& e) {
            fprintf(stderr,"reason failed: %s\n",e.what());
            return 1;
        }
    }
}
