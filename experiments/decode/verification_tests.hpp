#pragma once
#include "fork_tests.hpp"

namespace reasoning {
inline void verificationTests(Runner& runner,const Weights& w,const Tokenizer& tok) {
    auto check=[&](const Plan& p,const Facts& facts) {
        auto checked=verify(runner,w,p,facts);
        auto& o=checked.out;
        auto serving=runner.run(p,false,facts);
        require(std::memcmp(&o,&serving,sizeof(o))==0,"capture changed verification");
        auto plain=runner.run(p);
        require(o.greedy==plain.greedy && !std::memcmp(o.ids,plain.ids,sizeof(o.ids)) &&
                !std::memcmp(o.count,plain.count,sizeof(o.count)) &&
                !std::memcmp(o.scores,plain.scores,sizeof(o.scores)) &&
                plain.winner==unsigned(o.scores[1]>o.scores[0]),"proposal drift");
        if (o.winner==plain.winner)
            require(o.continued==plain.continued && !std::memcmp(o.tail,plain.tail,sizeof(o.tail)),
                    "matching selections gave different continuations");
        return checked;
    };
    const std::string query=" Now the ball belongs to";
    auto control=[&](std::string story,unsigned mask) {
        auto prompt=story+query;
        auto p=Plan::compile(tok.encode(prompt),seed(tok,"Lily"),seed(tok,"Tim"));
        require(check(p,compileFacts(tok,prompt)).out.mask==mask,"control failed");
    };
    control("Tim had the ball.",2);
    control("Lily had the hat.",3);
    control("Tim had the ball. Lily gave the ball to Tim.",0);
    control("Tim had the ball. Lily had the hat. Tim gave the hat to Lily.",0);
    control("Timmy had the ball.",0);
    control("Timmy had the ball. Lily and Timmy exchanged their things.",1);
    control("Tim had the ball. Tim gave the ball to Timmy. Lily received the ball from Timmy.",1);
    control("Tim had the ball.",2);
    auto reject=[&](const std::string& story) {
        try { compileFacts(tok,story+query); }
        catch (const std::runtime_error&) { return; }
        throw std::runtime_error("malformed fact accepted");
    };
    reject("Lily had the ball. Tim owned the ball.");
    reject("Tim gave the ball to Lily.");
    reject("Lily owned the ball. Lily received the ball from Lily.");
    reject("Lily lost the ball.");
    reject("Tim owned the cat.");
    reject("Lily had the ball. Tim had the hat");
    std::string many="Lily had the ball.";
    for (int i=0;i<16;++i) many+=" Lily and Tim swapped their things.";
    reject(many);
    auto invalid=[&](Facts f) {
        auto p=Plan::compile(tok.encode("Tim had the ball."+query),seed(tok,"Lily"),seed(tok,"Tim"));
        try { runner.run(p,false,f); }
        catch (const std::runtime_error&) { return; }
        throw std::runtime_error("invalid fact buffer accepted");
    };
    auto bad=compileFacts(tok,"Tim had the ball."+query);
    bad.count=17; invalid(bad);
    bad.count=1; bad.query=4; invalid(bad);
    bad.query=0; bad.events[0].object=4; invalid(bad);
    control("Lily owned the ball.",1);
    puts("E16 PASS unknown, contradiction, distractor conflict, absent choice, recovery and syntax controls");

    const std::string names[]={"Lily","Tim","Timmy"};
    const char* operations[]={"hold","give","swap","both"};
    unsigned total=0,greedy=0,likelihood=0,verified=0,symbolic=0;
    puts("verify,template,a,b,start,history,reverse,gold,greedy,logp,chosen,symbolic,score_a,score_b,prefix,decision,total,rel_L2");
    for (unsigned style:{0u,1u})
    for (unsigned i=0;i<2;++i) for (unsigned j=i+1;j<3;++j)
    for (unsigned start:{0u,1u}) for (unsigned h=0;h<4;++h) {
        const std::string pair[]={names[i],names[j]};
        auto& x=pair[start];
        auto& y=pair[1-start];
        std::string had=style ? " owned the " : " had the ";
        std::string prompt=x+had+"ball.";
        if (h&1) prompt+=style ? " "+y+" received the ball from "+x+"."
                               : " "+x+" gave the ball to "+y+".";
        if (h&2) prompt+=" "+pair[0]+" and "+pair[1]+
                         (style ? " exchanged their things." : " swapped their things.");
        prompt+=" "+pair[0]+had+"hat."+query;
        auto facts=compileFacts(tok,prompt);
        for (unsigned r:{0u,1u}) {
            auto p=Plan::compile(tok.encode(prompt),seed(tok,pair[r]),seed(tok,pair[1-r]));
            auto [o,err]=check(p,facts);
            // Express choices in the original name order, independent of seed order.
            unsigned gold=start^(h&1)^(h>>1);
            unsigned g=o.greedy^r, l=unsigned(o.scores[1]>o.scores[0])^r;
            unsigned mask=forwardMask(p,facts);
            require(mask==1 || mask==2,"task has no unique answer");
            unsigned v=o.winner^r,s=(mask-1)^r;
            ++total;
            greedy+=g==gold; likelihood+=l==gold; verified+=v==gold; symbolic+=s==gold;
            printf("verify,%u,%s,%s,%u,%s,%u,%u,%u,%u,%u,%u,%.9g,%.9g,%u,%u,%u,%.6g\n",
                   style,pair[0].c_str(),pair[1].c_str(),start,operations[h],r,gold,g,l,v,s,
                   o.scores[r],o.scores[1-r],p.prefix,o.evaluations-o.continued,o.evaluations,err);
        }
    }
    printf("E16 orders=%u greedy=%u likelihood=%u verified=%u symbolic=%u\n",
           total,greedy,likelihood,verified,symbolic);
    require(total==96 && verified==total && symbolic==total,"ownership check failed");
}
}
