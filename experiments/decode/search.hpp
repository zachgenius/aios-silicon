#pragma once
#include "pipeline.hpp"
#include <cstring>
#include <memory>
#include <random>
#include <sstream>

namespace search {
using namespace engine;
// E18 keeps policies 0..2 and its original visit limit. E19 reserves the finish.
// For outdegree <=3, at most 7*(1+3+9+27+81+162+162+162)=4249 descents.
inline constexpr unsigned fullTree=4352;
enum Policy : unsigned { Fixed, Symbolic, Model, GoalSymbolic=4, Neural, Hybrid };
enum Status : unsigned { Solved=1, Capped, Exhausted };
inline constexpr const char* policies[]={"fixed","symbolic","model","invalid","symbolic","neural","hybrid"};
inline constexpr const char* states[]={"invalid","solved","budget","exhausted"};

struct Route {
    unsigned ids[8],edges[8],finish,budget,policy;
    void validate() const {
        require(policy<=Model || (policy>=GoalSymbolic && policy<=Hybrid),"invalid route policy");
        require(budget>=1 && budget<=(policy>=GoalSymbolic ? fullTree : 64u) && finish<8,
                "bad route header");
        for (unsigned j=0;j<8;++j) {
            require(ids[j]>2 && ids[j]<vocab,"special or invalid word");
            if (policy>=GoalSymbolic) require(__builtin_popcount(edges[j])<=3,"outdegree exceeds three");
            require(edges[j]<256 && !(edges[j]&(1u<<j)),"invalid edge");
            for (unsigned i=0;i<j;++i) require(ids[j]!=ids[i],"duplicate word");
        }
    }
};

struct Output {
    unsigned status,visits,checks,pops,calls,steps,answer[8];
    unsigned char history[fullTree];

    void validate(const Route& r) const {
        require(status>=Solved && status<=Exhausted && visits && visits<=r.budget &&
                checks<=visits && pops<=visits && calls<=visits,"bad search counters");
        require(calls<=steps && steps<=visits,"invalid prefix work");
        if (r.policy==Model) require(calls && calls==steps,"missing model work");
        if (r.policy==Fixed || r.policy==Symbolic || r.policy==GoalSymbolic)
            require(!steps,"unexpected model work");
        if (status==Capped) require(visits==r.budget,"early cap");
        if (status==Exhausted) require(pops==visits,"live frames after exhaustion");
        if (status!=Solved) {
            for (unsigned v:answer) require(!v,"unverified answer");
            return;
        }
        require(checks && pops+8==visits && answer[7]==r.finish,"bad verified path");
        unsigned used=0;
        for (unsigned i=0;i<8;++i) {
            unsigned v=answer[i];
            require(v<8 && !(used & (1u<<v)),"repeated vertex");
            if (i) require(r.edges[answer[i-1]] & (1u<<v),"missing route edge");
            used|=1u<<v;
        }
    }
};
static_assert(sizeof(Route)==19*4 && sizeof(Output)==14*4+fullTree);

inline Route fixture(const Tokenizer& tok,unsigned number,bool shuffled,unsigned budget,bool goal=false) {
    require(number<32,"case must be 0..31");
    const char* sentences[]={"Once upon a time Lily was very happy",
        "One day Tim saw a big happy friend","Lily and Tim play with a little friend",
        "She was very happy to play with Timmy"};
    const char* fresh[]={"One day Timmy saw a little happy friend","Once upon a time Tim was very happy",
        "She was very happy to play with Lily","Timmy and Lily play with a big friend"};
    std::istringstream words(goal ? fresh[number%4] : sentences[number%4]);
    unsigned ids[8],edges[8]{},slot[8];
    std::mt19937 rng((goal?19000:18000)+number);
    for (unsigned i=0;i<8;++i) {
        std::string word;
        words>>word;
        auto tokens=tok.encode(word);
        require(tokens.size()==2,"fixture needs a single token per word");
        ids[i]=tokens[1];
        slot[i]=i;
        edges[i]=1u<<((i+1)%8);
        while (__builtin_popcount(edges[i])<3) {
            unsigned j=rng()%8;
            if (j!=i) edges[i]|=1u<<j;
        }
    }
    auto shuffle=[&](unsigned* a) {
        for (unsigned i=7;i>0;--i) std::swap(a[i],a[rng()%(i+1)]);
    };
    shuffle(slot);
    if (shuffled) shuffle(ids);
    Route r{};
    r.policy=goal ? GoalSymbolic : Fixed;
    r.finish=slot[7];
    r.budget=budget;
    for (unsigned i=0;i<8;++i) {
        r.ids[slot[i]]=ids[i];
        for (unsigned j=0;j<8;++j) if (edges[i]&(1u<<j)) r.edges[slot[i]]|=1u<<slot[j];
    }
    r.validate();
    return r;
}

// Each vertex is WORD=NEIGHBORS, with zero-based digits for outgoing slots.
inline Route parse(const Tokenizer& tok,unsigned finish,unsigned budget,char** args) {
    Route r{};
    r.finish=finish;
    r.budget=budget;
    for (unsigned i=0;i<8;++i) {
        std::string spec=args[i];
        auto eq=spec.find('=');
        require(eq!=std::string::npos && eq>0,"expected WORD=NEIGHBORS");
        auto tokens=tok.encode(spec.substr(0,eq));
        require(tokens.size()==2,"expected a one-token word");
        r.ids[i]=tokens[1];
        for (char digit:spec.substr(eq+1)) {
            require(digit>='0' && digit<='7',"expected neighbor slots 0..7");
            unsigned bit=1u<<(digit-'0');
            require(!(r.edges[i]&bit),"duplicate edge");
            r.edges[i]|=bit;
        }
    }
    r.validate();
    return r;
}

class Runner {
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipe;
    id<MTLBuffer> weights, cache, result, trace;
public:
    Runner(id<MTLDevice> gpu,id<MTLComputePipelineState> p,const Weights& w):pipe(p) {
        require(pipe && pipe.maxTotalThreadsPerThreadgroup>=dim,"unsupported search pipeline");
        queue=[gpu newCommandQueue];
        weights=[gpu newBufferWithBytes:&w length:sizeof(w) options:MTLResourceStorageModeShared];
        cache=[gpu newBufferWithLength:sizeof(Cache)*layers options:MTLResourceStorageModePrivate];
        result=[gpu newBufferWithLength:sizeof(Output) options:MTLResourceStorageModeShared];
        trace=[gpu newBufferWithLength:sizeof(float) options:MTLResourceStorageModeShared];
        require(queue && weights && cache && result && trace,"search allocation failed");
    }

    const float* logits() const { return static_cast<const float*>(trace.contents); }

    Output run(const Route& r,bool capture=false,double* gpuUs=nullptr) {
        r.validate();
        unsigned debug=capture;
        std::memset(result.contents,0,sizeof(Output));
        if (capture) {
            NSUInteger bytes=r.budget*vocab*sizeof(float);
            if (trace.length<bytes)
                trace=[queue.device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            require(trace!=nil,"search logit allocation failed");
            std::fill_n(static_cast<float*>(trace.contents),r.budget*vocab,NAN);
        }
        @autoreleasepool {
            auto cmd=[queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            require(enc!=nil,"search encoder failed");
            [enc setComputePipelineState:pipe];
            [enc setBuffer:weights offset:0 atIndex:0];
            [enc setBuffer:cache offset:0 atIndex:1];
            [enc setBytes:&r length:sizeof(r) atIndex:2];
            [enc setBuffer:result offset:0 atIndex:3];
            [enc setBuffer:trace offset:0 atIndex:4];
            [enc setBytes:&debug length:sizeof(debug) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(dim,1,1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            require(cmd.status==MTLCommandBufferStatusCompleted,"search command failed");
            if (gpuUs) *gpuUs=1e6*(cmd.GPUEndTime-cmd.GPUStartTime);
        }
        Output o;
        std::memcpy(&o,result.contents,sizeof(o));
        o.validate(r);
        return o;
    }
};

inline void demo(Runner& runner,const Tokenizer& tok,Route r) {
    printf("finish=%u%s\n",r.finish,tok.piece(0,r.ids[r.finish]).c_str());
    for (unsigned policy:{Fixed,Symbolic,Model}) {
        r.policy=policy;
        auto o=runner.run(r);
        printf("%s status=%s visits=%u/%u checks=%u backtracks=%u forwards=%u\n",
               policies[policy],states[o.status],o.visits,r.budget,o.checks,o.pops,o.calls);
        // Display complete attempts after the command has finished.
        unsigned path[8]{};
        for (unsigned j=0;j<o.visits;++j) {
            unsigned depth=o.history[j]>>3;
            require(depth<8,"bad path depth");
            path[depth]=o.history[j]&7;
            if (depth!=7) continue;
            bool accepted=o.status==Solved && j+1==o.visits;
            std::string text;
            for (auto v:path) text+=tok.piece(0,r.ids[v]);
            printf("  visit=%u %s%s\n",j+1,accepted?"verified":"rejected",text.c_str());
        }
    }
}
}
