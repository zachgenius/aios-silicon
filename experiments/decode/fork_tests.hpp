#pragma once
#include "fork.hpp"

namespace reasoning {
inline bool terminal(unsigned x) { return x==1 || x==2; }

inline unsigned best(const Vec<vocab>& x) {
    return unsigned(std::max_element(x.begin(),x.end())-x.begin());
}

inline double logp(const Vec<vocab>& x,unsigned id) {
    double peak=x[best(x)], z=0;
    for (double v:x) z+=std::exp(v-peak);
    return double(x[id])-peak-std::log(z);
}

// Independent state per path. No GPU branch selection or shared CPU cursor is
// used to construct the reference. The winning continuation is replayed again.
struct Checked {
    Output out;
    double worst=0;
};

// Independent forward solver for tests only. No model evaluations.
inline unsigned forwardMask(const Plan& p,const Facts& f) {
    unsigned owner[4]{};
    for (unsigned j=0;j<f.count;++j) {
        auto [op,obj,a,b]=f.events[j];
        if (op==Initial) owner[obj]=a;
        if (op==Give) {
            if (owner[obj]!=a) return 0;
            owner[obj]=b;
        }
        if (op==Swap) for (auto& who:owner)
            who=who==a ? b : who==b ? a : who;
    }
    unsigned answer=owner[f.query];
    if (!answer) return 3;
    return unsigned(answer==p.seeds[0]) | (unsigned(answer==p.seeds[1])<<1);
}

inline Checked verify(Runner& runner,const Weights& w,const Plan& p,const Facts& f={}) {
    Checked result{runner.run(p,true,f)};
    const auto& o=result.out;
    const float* trace=runner.debugLogits();
    unsigned step=0;
    auto check=[&](const Vec<vocab>& v) {
        require(step<o.evaluations,"missing logit step");
        double err=0, norm=0;
        for (int j=0;j<vocab;++j) {
            double ref=v[j], diff=trace[step*vocab+j]-ref;
            err+=diff*diff;
            norm+=ref*ref;
        }
        double rel=std::sqrt(err/norm);
        if (!(rel<1e-4)) {
            fprintf(stderr,"fork step=%u relative_error=%.6g\n",step,rel);
            throw std::runtime_error("isolated replay diverged");
        }
        result.worst=std::max(result.worst,rel);
        ++step;
    };
    double scores[2]{};
    Tokens ids[2];
    for (unsigned b=0;b<2;++b) {
        auto cpu=std::make_unique<Decoder>(w);
        Vec<vocab> logits;
        for (unsigned j=0;j<p.prefix;++j) {
            logits=cpu->step(p.prompt[j]);
            if (b==0) check(logits);
        }
        require(o.greedy==unsigned(logits[p.seeds[1]]>logits[p.seeds[0]]),"greedy baseline mismatch");
        for (unsigned j=0;j<p.horizon;++j) {
            if (j) {
                logits=cpu->step(ids[b].back());
                check(logits);
            }
            unsigned id=j?best(logits):p.seeds[b];
            ids[b].push_back(id);
            scores[b]+=logp(logits,id);
            if (terminal(id)) break;
        }
        scores[b]/=ids[b].size();
        require(o.count[b]==ids[b].size() && std::equal(ids[b].begin(),ids[b].end(),o.ids[b]),
                "candidate tokens mismatch");
        require(std::abs(o.scores[b]-scores[b])<1e-4,"candidate score mismatch");
    }
    unsigned mask=forwardMask(p,f);
    require(mask==o.mask,"GPU and CPU consistency checks differ");
    if (!mask) {
        require(o.winner==2 && !o.continued && step==o.evaluations,"rejection resumed a branch");
        for (unsigned j=step*vocab;j<p.evaluations*vocab;++j)
            require(std::isnan(trace[j]),"logit write after rejection");
        return result;
    }
    unsigned win=mask==3 ? unsigned(scores[1]>scores[0]) : mask-1;
    require(o.winner==win,"winner mismatch");
    auto cpu=std::make_unique<Decoder>(w);
    for (unsigned j=0;j<p.prefix;++j) cpu->step(p.prompt[j]);
    for (size_t j=1;j<ids[win].size();++j) cpu->step(ids[win][j-1]);
    unsigned id=ids[win].back(), n=0;
    while (!terminal(id) && n<p.extra) {
        auto logits=cpu->step(id);
        check(logits);
        id=best(logits);
        require(n<o.continued && o.tail[n]==id,"resumed token mismatch");
        ++n;
    }
    require(n==o.continued && step==o.evaluations,"incorrect stop or work count");
    for (unsigned j=step*vocab;j<p.evaluations*vocab;++j)
        require(std::isnan(trace[j]),"logit write past stop");
    return result;
}

inline void forkTests(id<MTLDevice> gpu,id<MTLComputePipelineState> pipe,const Weights& w,
                      const Tokenizer& tok) {
    Runner runner(gpu,pipe,w);
    unsigned a=seed(tok,"Lily"),b=seed(tok,"Tim");
    auto plan=Plan::compile(tok.encode("One day"),a,b);
    auto check=[](const char* label,Runner& r,const Weights& model,const Plan& p) {
        auto [o,err]=verify(r,model,p);
        printf("PASS %s winner=%u lengths=%u,%u tail=%u work=%u rows=%u reused=%u max_rel_L2=%.6g\n",
               label,o.winner,o.count[0],o.count[1],o.continued,o.evaluations,p.rows,o.reused,err);
        return o;
    };
    auto x=check("first",runner,w,plan);
    auto reversed=plan;
    std::swap(reversed.seeds[0],reversed.seeds[1]);
    auto y=check("reversed",runner,w,reversed);
    require(x.winner!=y.winner && x.continued==y.continued && x.reused==7 &&
            std::equal(x.tail,x.tail+x.continued,y.tail),"order or release failure");
    auto other=Plan::compile(tok.encode("The sky was blue."),b,a,3,0);
    check("no_tail",runner,w,other);
    auto again=runner.run(plan);
    require(std::memcmp(&again,&x,sizeof(x))==0,"serving and debug paths differ");

    auto invalid=[&](Plan p) {
        try { runner.run(p); }
        catch (const std::runtime_error&) { return; }
        throw std::runtime_error("invalid plan accepted");
    };
    auto bad=plan;
    bad.budget=bad.evaluations-1; invalid(bad);
    bad=plan; ++bad.rows; invalid(bad);
    bad=plan; ++bad.evaluations; invalid(bad);
    bad=plan; bad.seeds[1]=a; invalid(bad);
    bad=plan; bad.prompt[0]=vocab; invalid(bad);
    bad=plan; bad.version=0; invalid(bad);
    bad=plan; bad.horizon=33; invalid(bad);
    bad=plan; bad.prefix=0; invalid(bad);
    bad=plan; bad.extra=505; bad.rows=bad.prefix+7+505;
    bad.evaluations=bad.budget=bad.prefix+14+505; invalid(bad);
    check("after_nine_rejections",runner,w,plan);

    auto synthetic=std::make_unique<Weights>();
    synthetic->final_norm.fill(1);
    synthetic->embed[1][0]=synthetic->embed[a][0]=synthetic->embed[b][0]=1;
    synthetic->embed[2][0]=2;
    Runner eos(gpu,pipe,*synthetic);
    auto stop=check("tie_and_eos",eos,*synthetic,Plan::compile({1},a,b));
    require(stop.winner==0 && stop.count[0]==2 && stop.ids[0][1]==2 && !stop.continued,"EOS tie failure");

    // Force the SECOND branch to win and continue all the way to logical row 511.
    synthetic->embed[2][0]=0;
    synthetic->embed[b][0]=2;
    Runner full(gpu,pipe,*synthetic);
    auto boundary=Plan::compile({1},a,b,2,510,513);
    auto limit=check("row_511",full,*synthetic,boundary);
    require(limit.winner==1 && limit.continued==510 && boundary.rows==512,"full cache failure");
    check("after_full_cache",full,*synthetic,Plan::compile({1},b,a,2,3,6));
    puts("E13 PASS isolated replay, rollback, selection, row reuse, budget and recovery");
}

// No answer labels in the request. Compute ownership from the transfer list
// separately, after constructing the text. Both people appear in both roles.
inline void ownership(Runner& runner,const Weights& w,const Tokenizer& tok) {
    const std::string name[]={"Lily","Tim"};
    unsigned a=seed(tok,name[0]),b=seed(tok,name[1]);
    unsigned correct[2]{},greedy[2]{},gains=0,losses=0,work=0,baseline=0,saved=0,peak=0;
    double worst=0;
    puts("case,object,start,transfers,gold,greedy,winner,lily_logp,tim_logp,prefix,work,rows,reused,rel_L2");
    for (std::string obj:{"ball","book","hat","toy"})
    for (unsigned start:{0u,1u}) for (unsigned times:{1u,2u}) {
        std::string prompt=name[start]+" had the "+obj+".";
        unsigned owner=start;
        for (unsigned t=0;t<times;++t) {
            prompt+=" "+name[owner]+" gave the "+obj+" to "+name[1-owner]+".";
            owner=1-owner;
        }
        prompt+=" Now the "+obj+" belongs to";
        auto p=Plan::compile(tok.encode(prompt),a,b,8,8,128);
        auto [o,err]=verify(runner,w,p);
        auto live=runner.run(p);
        require(std::memcmp(&live,&o,sizeof(o))==0,"capture changed program output");
        unsigned gold=(start+times)%2;
        require(owner==gold,"invalid task instance");
        bool g=o.greedy==gold,win=o.winner==gold;
        greedy[times-1]+=g; correct[times-1]+=win;
        gains+=win&&!g; losses+=g&&!win;
        work+=o.evaluations; baseline+=p.prefix; saved+=p.prefix;
        peak=std::max(peak,p.rows);
        worst=std::max(worst,err);
        printf("case,%s,%u,%u,%u,%u,%u,%.6f,%.6f,%u,%u,%u,%u,%.6g\n",
               obj.c_str(),start,times,gold,o.greedy,o.winner,o.scores[0],o.scores[1],
               p.prefix,o.evaluations,p.rows,o.reused,err);
    }
    printf("E15 cases=16 greedy=%u/16 fork=%u/16 gains=%u losses=%u one_transfer=%u->%u two_transfers=%u->%u\n",
           greedy[0]+greedy[1],correct[0]+correct[1],gains,losses,greedy[0],correct[0],greedy[1],correct[1]);
    printf("E15 greedy_decision_steps=%u fork_with_tail_steps=%u avoided_prefix_steps=%u peak_reserved_rows=%u max_rel_L2=%.6g\n",
           baseline,work,saved,peak,worst);
}
}
