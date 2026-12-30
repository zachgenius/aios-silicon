#pragma once
#include "search.hpp"
#include <set>

namespace search {
// Independent recursive traversal. Rebuild BOS and the active path in a fresh
// CPU decoder for every model decision, including immediately after rollback.
struct Reference {
    const Weights& w;
    const Route& r;
    const float* trace;
    Output o{};
    unsigned path[8]{};
    double worst=0;
    std::set<Tokens> prefixes{};

    Vec<vocab> replay(unsigned depth) {
        // DFS materializes each ancestor of a scored frame only once.
        for (unsigned i=0;i<=depth;++i) prefixes.emplace(path,path+i);
        o.steps=prefixes.size();
        auto cpu=std::make_unique<Decoder>(w);
        auto scores=cpu->step(1);
        for (unsigned i=0;i<depth;++i) scores=cpu->step(r.ids[path[i]]);
        double error=0,norm=0;
        require(o.calls<r.budget,"reference logit overflow");
        for (unsigned j=0;j<vocab;++j) {
            double ref=scores[j],delta=trace[o.calls*vocab+j]-ref;
            error+=delta*delta;
            norm+=ref*ref;
        }
        ++o.calls;
        double rel=std::sqrt(error/std::max(1e-20,norm));
        require(rel<1e-4,"active prefix differs after rollback");
        worst=std::max(worst,rel);
        return scores;
    }

    bool visit(unsigned depth) {
        if (depth==8) {
            ++o.checks;
            if (path[7]!=r.finish) return false;
            o.status=Solved;
            std::copy_n(path,8,o.answer);
            return true;
        }
        std::vector<unsigned> choices;
        auto used=[&](unsigned v) {
            return std::find(path,path+depth,v)!=path+depth;
        };
        auto allowed=[&](unsigned v,unsigned pos) {
            return !used(v) && (r.policy<GoalSymbolic || ((pos==7)==(v==r.finish)));
        };
        for (unsigned v=0;v<8;++v)
            if (allowed(v,depth) && (!depth || (r.edges[path[depth-1]]&(1u<<v)))) choices.push_back(v);
        if (choices.empty()) return false;
        if (o.visits==r.budget) { o.status=Capped; return true; }

        unsigned rank[8]{};
        std::set<unsigned> ranks;
        if (r.policy==Symbolic || r.policy==GoalSymbolic || r.policy==Hybrid) {
            for (unsigned v:choices) {
                unsigned count=0;
                for (unsigned j=0;j<8;++j) count+=allowed(j,depth+1) && (r.edges[v]&(1u<<j));
                rank[v]=count ? count : 9u;
                ranks.insert(rank[v]);
            }
        }
        bool score=r.policy==Model || (r.policy==Neural && choices.size()>1) ||
                   (r.policy==Hybrid && ranks.size()<choices.size());
        Vec<vocab> logits{};
        if (score) logits=replay(depth);
        std::stable_sort(choices.begin(),choices.end(),[&](unsigned a,unsigned b) {
            if (rank[a]!=rank[b]) return rank[a]<rank[b];
            return logits[r.ids[a]]>logits[r.ids[b]];
        });
        for (unsigned v:choices) {
            if (o.visits==r.budget) { o.status=Capped; return true; }
            path[depth]=v;
            o.history[o.visits++]=depth*8+v;
            if (visit(depth+1)) return true;
            ++o.pops;
        }
        return false;
    }
};

inline Output checked(Runner& runner,const Weights& w,const Route& r,double& worst) {
    auto o=runner.run(r,true);
    Reference ref{w,r,runner.logits()};
    if (!ref.visit(0)) ref.o.status=Exhausted;
    require(!std::memcmp(&o,&ref.o,sizeof(o)),"reference visit, outcome or work mismatch");
    for (unsigned i=o.calls*vocab;i<r.budget*vocab;++i)
        require(std::isnan(runner.logits()[i]),"logits past end");
    worst=ref.worst;
    auto serving=runner.run(r);
    require(!std::memcmp(&o,&serving,sizeof(o)),"uncaptured search differs");
    return o;
}

inline void controls(Runner& runner,const Weights& w,const Tokenizer& tok,id<MTLDevice> gpu,
                     id<MTLComputePipelineState> pipe) {
    auto route=fixture(tok,0,false,8);
    for (unsigned v=0;v<8;++v) route.edges[v]=v==7 ? 0u : 1u<<(v+1);
    route.finish=7;
    double err;
    auto exact=checked(runner,w,route,err);
    require(exact.status==Solved && exact.visits==8,"failed exact cap");
    route.budget=7;
    auto shortRun=checked(runner,w,route,err);
    require(shortRun.status==Capped && !shortRun.checks,"checked before terminal");
    route.budget=36;
    route.finish=0;
    auto none=checked(runner,w,route,err);
    require(none.status==Exhausted && none.visits==36 && none.checks==1,"exhaustion control failed");

    // At depth six, the first ordering fails at depth eight. Its sibling
    // must reuse the prefix, overwrite row seven and pass on visit ten.
    route.edges[5]|=1u<<7;
    route.edges[7]=1u<<6;
    route.finish=6;
    route.budget=10;
    auto tie=std::make_unique<Weights>();
    tie->final_norm.fill(1);
    tie->embed[1][0]=1;
    tie->embed[2][0]=2;
    for (auto id:route.ids) tie->embed[id][0]=1;
    Runner synthetic(gpu,pipe,*tie);
    route.policy=Model;
    auto recovered=checked(synthetic,*tie,route,err);
    require(recovered.status==Solved && recovered.checks==2 && recovered.pops==2 &&
            recovered.visits==10 && recovered.calls==9 && recovered.answer[6]==7,
            "EOS masking, ties or delayed verification failed");
    route.budget=8;
    auto rejected=checked(synthetic,*tie,route,err);
    require(rejected.status==Capped && rejected.checks==1 && rejected.pops==2,"wrong answer leaked");

    route=fixture(tok,7,true,64);
    route.policy=Model;
    auto first=checked(runner,w,route,err);
    auto invalid=[&](Route bad) {
        try { bad.validate(); }
        catch (const std::runtime_error&) { return; }
        throw std::runtime_error("malformed route accepted");
    };
    auto bad=route;
    bad.budget=0; invalid(bad);
    bad.budget=65; invalid(bad);
    bad=route; bad.finish=8; invalid(bad);
    bad=route; bad.policy=3; invalid(bad);
    bad=route; bad.ids[0]=2; invalid(bad);
    bad=route; bad.ids[0]=bad.ids[1]; invalid(bad);
    bad=route; bad.edges[0]|=1; invalid(bad);
    bad=route; bad.edges[2]=256; invalid(bad);
    auto other=fixture(tok,3,false,32);
    other.policy=Model;
    checked(runner,w,other,err);
    auto again=runner.run(route);
    require(!std::memcmp(&again,&first,sizeof(first)),"cache leaked between requests");
    puts("E18 PASS exact cap, exhaust, rejected goal then sibling, EOS masking, ties, eight invalid inputs, A/B/A");
}

inline std::string history(const Output& o) {
    const char* alphabet="ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    std::string text;
    for (unsigned j=0;j<o.visits;++j) text+=alphabet[o.history[j]];
    return text;
}

inline void tests(id<MTLDevice> gpu,id<MTLComputePipelineState> pipe,const Weights& w,const Tokenizer& tok) {
    Runner runner(gpu,pipe,w);
    controls(runner,w,tok,gpu,pipe);
    unsigned solved[2][3][3]{},backtracked=0;
    const unsigned caps[]={8,16,32};
    puts("route,case,shuffle,cap,policy,status,visits,checks,pops,calls,history,rel_L2,us0,us1,us2");
    for (unsigned id=0;id<32;++id) {
        Output aligned[3][3]{};
        for (unsigned shuffle=0;shuffle<2;++shuffle) {
            auto r=fixture(tok,id,shuffle,16);
            printf("graph,%u,%u,%u",id,shuffle,r.finish);
            for (auto m:r.edges) printf(",%u",m);
            for (auto v:r.ids) printf(",%u",v);
            puts("");
            for (unsigned k=0;k<3;++k) {
                r.budget=caps[k];
                Output runs[3]{};
                double error[3]{},us[3][3]{};
                for (unsigned p=0;p<3;++p) {
                    r.policy=p;
                    auto o=checked(runner,w,r,error[p]);
                    runs[p]=o;
                    if (!shuffle) aligned[k][p]=o;
                    else if (p!=Model)
                        require(!std::memcmp(&o,&aligned[k][p],sizeof(o)),"symbolic search used labels");
                    solved[shuffle][k][p]+=o.status==Solved;
                    backtracked+=p==Model && o.status==Solved && o.checks>1;
                }
                if (r.budget==16) for (unsigned round=0;round<3;++round)
                    for (unsigned slot=0;slot<3;++slot) {
                        unsigned p=(round+slot+id+shuffle)%3;
                        r.policy=p;
                        auto timed=runner.run(r,false,&us[p][round]);
                        require(us[p][round]>0 && !std::memcmp(&timed,&runs[p],sizeof(timed)),
                                "timed route drift or missing timestamp");
                    }
                for (unsigned p=0;p<3;++p) {
                    auto& o=runs[p];
                    printf("route,%u,%u,%u,%s,%s,%u,%u,%u,%u,%s,%.7g,%.6f,%.6f,%.6f\n",
                           id,shuffle,r.budget,policies[p],states[o.status],o.visits,o.checks,o.pops,
                           o.calls,history(o).c_str(),error[p],us[p][0],us[p][1],us[p][2]);
                }
            }
        }
        fflush(stdout);
    }
    for (unsigned s=0;s<2;++s) for (unsigned k=0;k<3;++k)
        printf("E18 shuffled=%u cap=%u cases=32 fixed=%u symbolic=%u model=%u\n",
               s,caps[k],solved[s][k][0],solved[s][k][1],solved[s][k][2]);
    printf("E18 PASS matched 576 traversals, model solves after failed full checks=%u\n",backtracked);
}
}
