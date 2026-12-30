#pragma once
#include "search_tests.hpp"

namespace search {
inline constexpr unsigned goalPolicies[]={GoalSymbolic,Neural,Hybrid};

struct Measurement {
    Output out;
    double wallUs,gpuUs;
    bool meets(double limitUs) const { return out.status==Solved && wallUs<=limitUs; }
};

inline Measurement measure(Runner& runner,const Route& r) {
    double gpuUs=0;
    auto start=Clock::now();
    auto o=runner.run(r,false,&gpuUs);
    double wallUs=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
    require(wallUs>0 && gpuUs>0 && std::isfinite(gpuUs),"invalid search timestamps");
    return {o,wallUs,gpuUs};
}

inline void hybridDemo(Runner& runner,const Tokenizer& tok,Route r,unsigned deadlineUs) {
    printf("finish=%u%s ",r.finish,tok.piece(0,r.ids[r.finish]).c_str());
    if (deadlineUs) printf("deadline_us=%u (late results discarded after completion)\n",deadlineUs);
    else printf("node_limit=%u\n",r.budget);
    for (auto p:goalPolicies) {
        r.policy=p;
        runner.run(r);
        auto m=measure(runner,r);
        auto& o=m.out;
        bool late=deadlineUs && m.wallUs>deadlineUs;
        printf("%s status=%s visits=%u pops=%u scores=%u forwards=%u catchup=%u wall_us=%.2f gpu_us=%.2f\n",
               policies[p],late?"late":states[o.status],o.visits,o.pops,o.calls,o.steps,
               o.steps-o.calls,m.wallUs,m.gpuUs);
        if (!late && o.status==Solved) {
            std::string text;
            for (auto v:o.answer) text+=tok.piece(0,r.ids[v]);
            printf("  verified%s\n",text.c_str());
        }
    }
}

inline void hybridControls(id<MTLDevice> gpu,id<MTLComputePipelineState> pipe,const Tokenizer& tok) {
    // Identical legal logits fix tie order. Only BOS and depth three need
    // scores. At slot 2 the 3,5,6 suffix fails and 4,3,5,6,7 succeeds.
    auto tie=std::make_unique<Weights>();
    tie->final_norm.fill(1);
    auto r=fixture(tok,0,false,11,true);
    unsigned edges[]={2,4,24,32,8,64,128,0};
    std::copy_n(edges,8,r.edges);
    r.finish=7;
    tie->embed[1][0]=1;
    for (auto id:r.ids) tie->embed[id][0]=1;
    Runner runner(gpu,pipe,*tie);
    double err;
    for (auto policy:goalPolicies) {
        r.policy=policy;
        auto o=checked(runner,*tie,r,err);
        require(o.status==Solved && o.visits==11 && o.pops==3 && o.answer[3]==4,"goal rollback failed");
        if (policy!=GoalSymbolic) require(o.calls==2 && o.steps==4,"deferred prefix accounting failed");
        Measurement sample{o,2000,1000};
        require(sample.meets(2000) && !sample.meets(1999),"deadline boundary failed");
        r.budget=10;
        require(checked(runner,*tie,r,err).status==Capped,"cap allowed late result");
        r.budget=11;
    }
    r.policy=Hybrid;
    r.edges[6]=0;
    r.budget=fullTree;
    require(checked(runner,*tie,r,err).status==Exhausted,"unsolvable graph accepted");
    r.edges[0]=30;
    try { r.validate(); }
    catch (const std::runtime_error&) {
        puts("E19 PASS forced steps, tied ranks, two deferred rows, rollback, cap, exhaustion, deadline and degree");
        return;
    }
    throw std::runtime_error("unbounded graph accepted");
}

inline void hybridTests(id<MTLDevice> gpu,id<MTLComputePipelineState> pipe,const Weights& w,const Tokenizer& tok) {
    hybridControls(gpu,pipe,tok);
    Runner runner(gpu,pipe,w);
    constexpr unsigned limits[]={8,16,32,fullTree};
    constexpr unsigned orders[][3]={{0,1,2},{1,2,0},{2,0,1},{2,1,0},{0,2,1},{1,0,2}};
    unsigned solved[2][3]{},onTime[2][3]{},rolled=0,deferred=0;
    puts("hpath,case,shuffle,limit,policy,status,visits,pops,checks,scores,steps,history,rel_L2");
    puts("hclock,case,shuffle,round,slot,policy,wall_us,gpu_us");
    for (unsigned id=0;id<32;++id) {
        Output aligned[4]{};
        for (unsigned shuffle=0;shuffle<2;++shuffle) {
            Route r=fixture(tok,id,shuffle,fullTree,true);
            printf("hgraph,%u,%u,%u",id,shuffle,r.finish);
            for (auto m:r.edges) printf(",%u",m);
            for (auto v:r.ids) printf(",%u",v);
            puts("");
            Output full[3]{};
            for (unsigned j=0;j<3;++j) {
                r.policy=goalPolicies[j];
                for (int k=3;k>=0;--k) {
                    r.budget=limits[k];
                    double err;
                    auto o=checked(runner,w,r,err);
                    if (k==3) {
                        require(o.status==Solved && o.visits<fullTree,"unrestricted traversal failed");
                        full[j]=o;
                        rolled+=j==2 && o.pops>0;
                        deferred+=j==2 && o.steps>o.calls;
                    } else {
                        auto& ref=full[j];
                        require(o.visits==std::min(ref.visits,r.budget) &&
                                !std::memcmp(o.history,ref.history,o.visits) &&
                                (o.status==Solved)==(ref.visits<=r.budget),"prefix mismatch at visit cap");
                    }
                    if (j==0) {
                        if (!shuffle) aligned[k]=o;
                        else require(!std::memcmp(&aligned[k],&o,sizeof(o)),"symbolic result used labels");
                    }
                    if (k==1) solved[shuffle][j]+=o.status==Solved;
                    printf("hpath,%u,%u,%u,%s,%s,%u,%u,%u,%u,%u,%s,%.7g\n",id,shuffle,
                           r.budget,policies[r.policy],states[o.status],o.visits,o.pops,o.checks,
                           o.calls,o.steps,history(o).c_str(),err);
                }
            }
            r.budget=fullTree;
            for (auto p:goalPolicies) {
                r.policy=p;
                runner.run(r);
            }
            Measurement samples[6][3];
            for (unsigned round=0;round<6;++round) for (unsigned slot=0;slot<3;++slot) {
                unsigned j=orders[(round+id+shuffle)%6][slot];
                r.policy=goalPolicies[j];
                auto& sample=samples[round][slot];
                sample=measure(runner,r);
                require(!std::memcmp(&sample.out,&full[j],sizeof(Output)),"timed search drift");
                onTime[shuffle][j]+=sample.meets(2000);
            }
            for (unsigned round=0;round<6;++round) for (unsigned slot=0;slot<3;++slot) {
                unsigned j=orders[(round+id+shuffle)%6][slot];
                auto& sample=samples[round][slot];
                printf("hclock,%u,%u,%u,%u,%s,%.6f,%.6f\n",id,shuffle,round,slot,
                       policies[goalPolicies[j]],sample.wallUs,sample.gpuUs);
            }
        }
        fflush(stdout);
    }
    for (unsigned s=0;s<2;++s) for (unsigned j=0;j<3;++j)
        printf("E19 shuffled=%u policy=%s node16=%u/32 deadline2000us=%u/192\n",s,
               policies[goalPolicies[j]],solved[s][j],onTime[s][j]);
    printf("E19 PASS 768 paths 1152 timings hybrid_rollback=%u hybrid_catchup=%u\n",rolled,deferred);
}
}
