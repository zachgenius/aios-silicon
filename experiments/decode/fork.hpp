#pragma once
#include "facts.hpp"
#include <memory>
#include <cstring>

namespace reasoning {
using namespace engine;

// Little-endian fixed-shape ABI. Validate derived bounds on compilation AND load.
struct Plan {
    unsigned version=1, prefix=0, horizon=0, extra=0, budget=0, rows=0, evaluations=0;
    unsigned seeds[2]{}, prompt[context]{};

    void validate() const {
        require(version==1 && prefix && prefix<=context && prompt[0]==1,"invalid plan header");
        for (unsigned i=0;i<prefix;++i) require(prompt[i]<vocab,"invalid prompt ID");
        for (unsigned id:seeds) require(id>2 && id<vocab,"invalid candidate ID");
        require(seeds[0]!=seeds[1],"candidates must differ");
        require(horizon>=2 && horizon<=32 && extra<=context,"invalid branch bounds");
        auto span=horizon-1;
        require(rows==prefix+span+std::max(span,extra) && rows<=context,"KV capacity exceeded");
        require(evaluations==prefix+2*span+extra && evaluations<=budget,"evaluation budget exceeded");
    }

    static Plan compile(const Tokens& ids,unsigned left,unsigned right,
                        unsigned h=8,unsigned tail=8,unsigned cap=128) {
        require(ids.size()<=context,"oversized prefix");
        Plan p;
        p.prefix=ids.size();
        std::copy(ids.begin(),ids.end(),p.prompt);
        p.seeds[0]=left; p.seeds[1]=right;
        p.horizon=h; p.extra=tail; p.budget=cap;
        p.rows=p.prefix+(h-1)+std::max(h-1,tail);
        p.evaluations=p.prefix+2*(h-1)+tail;
        p.validate();
        return p;
    }
};

struct Output {
    unsigned winner,greedy,count[2],continued,evaluations,reused;
    float scores[2];
    unsigned ids[2][32],tail[context],mask;

    void validate(const Plan& p,unsigned added) const {
        require(mask<=3 && (mask ? winner<2 && (mask & (1u<<winner)) : winner==2 && !continued),
                "invalid consistency mask or winner");
        require(greedy<2 && continued<=p.extra,"invalid GPU selection");
        for (unsigned b=0;b<2;++b) {
            require(count[b]>=1 && count[b]<=p.horizon && ids[b][0]==p.seeds[b]
                    && std::isfinite(scores[b]),"invalid candidate");
            for (unsigned j=0;j<count[b];++j) require(ids[b][j]<vocab,"invalid candidate token");
        }
        for (unsigned j=0;j<continued;++j) require(tail[j]<vocab,"invalid continuation");
        require(evaluations==p.prefix+added+count[0]+count[1]-2+continued && evaluations<=p.evaluations+added,
                "invalid evaluation count");
        require(reused==std::min(continued,p.horizon-1),"incorrect released range");
    }
};
static_assert(sizeof(Plan)==521*4 && sizeof(Output)==586*4);

inline Plan loadPlan(const char *path) {
    std::ifstream file(path,std::ios::binary);
    Plan p;
    read(file,p);
    require(file.peek()==EOF,"trailing program data");
    p.validate();
    return p;
}

struct ForkTiming {
    bool repeatPrefix;
    double wallMs=0,gpuMs=0;
};

class Runner {
    id<MTLDevice> gpu;
    id<MTLComputePipelineState> pipe;
    id<MTLCommandQueue> queue;
    id<MTLBuffer> weights, cache, trace, result;
public:
    Runner(id<MTLDevice> device,id<MTLComputePipelineState> pipeline,const Weights& w)
        :gpu(device),pipe(pipeline) {
        require(pipe && pipe.maxTotalThreadsPerThreadgroup>=dim,"unsupported fork pipeline");
        queue=[gpu newCommandQueue];
        weights=[gpu newBufferWithBytes:&w length:sizeof(w) options:MTLResourceStorageModeShared];
        cache=[gpu newBufferWithLength:sizeof(Cache)*layers options:MTLResourceStorageModePrivate];
        trace=[gpu newBufferWithLength:sizeof(float) options:MTLResourceStorageModeShared];
        result=[gpu newBufferWithLength:sizeof(Output) options:MTLResourceStorageModeShared];
        require(queue && weights && cache && trace && result,"fork buffer allocation failed");
    }

    Output run(const Plan& p,bool capture=false,const Facts& facts={},ForkTiming* timing=nullptr) {
        facts.validate();
        p.validate();
        bool repeat=timing && timing->repeatPrefix;
        unsigned added=repeat ? p.prefix : 0;
        require(!timing || !capture,"timing requires capture off");
        require(p.evaluations+added<=p.budget,"benchmark exceeds budget");
        unsigned mode=unsigned(capture) | (unsigned(repeat)<<1);
        if (capture) {
            NSUInteger bytes=p.evaluations*vocab*sizeof(float);
            if (trace.length<bytes) trace=[gpu newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            require(trace!=nil,"missing logit storage");
            std::fill_n(static_cast<float*>(trace.contents),p.evaluations*vocab,NAN);
        }
        std::memset(result.contents,0,sizeof(Output));
        @autoreleasepool {
            auto start=Clock::now();
            auto cmd=[queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            require(enc!=nil,"fork command failed");
            [enc setComputePipelineState:pipe];
            [enc setBuffer:weights offset:0 atIndex:0];
            [enc setBuffer:cache offset:0 atIndex:1];
            [enc setBuffer:trace offset:0 atIndex:2];
            [enc setBuffer:result offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc setBytes:&mode length:sizeof(mode) atIndex:5];
            [enc setBytes:&facts length:sizeof(facts) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(dim,1,1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (timing) {
                timing->wallMs=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
                timing->gpuMs=(cmd.GPUEndTime-cmd.GPUStartTime)*1e3;
            }
            if (cmd.status!=MTLCommandBufferStatusCompleted) {
                NSLog(@"%@",cmd.error);
                throw std::runtime_error("fork processing failed");
            }
        }
        Output out;
        std::memcpy(&out,result.contents,sizeof(out));
        out.validate(p,added);
        require(facts.count || out.mask==3,"unexpected filter on ordinary fork");
        return out;
    }

    const float* debugLogits() const { return static_cast<const float*>(trace.contents); }
};

inline void printResult(const Tokenizer& tok,const Plan& p,const Output& out) {
    for (unsigned b=0;b<2;++b) {
        unsigned prev=p.prompt[p.prefix-1];
        std::string text;
        for (unsigned j=0;j<out.count[b];++j) {
            text+=tok.piece(prev,out.ids[b][j]);
            prev=out.ids[b][j];
        }
        printf("candidate=%u mean_logp=%.6f text=%s\n",b,out.scores[b],text.c_str());
    }
    if (!out.mask) {
        printf("no consistent candidate, no continuation, evaluations=%u\n",out.evaluations);
        return;
    }
    unsigned b=out.winner,prev=p.prompt[p.prefix-1];
    std::string text;
    for (unsigned j=0;j<out.count[b]+out.continued;++j) {
        unsigned id=j<out.count[b]?out.ids[b][j]:out.tail[j-out.count[b]];
        text+=tok.piece(prev,id);
        prev=id;
    }
    printf("winner=%u greedy=%u evaluations=%u/%u rows=%u released_rows_used=%u stop=%s\n",
           b,out.greedy,out.evaluations,p.budget,p.rows,out.reused,prev==1||prev==2?"eos":"length");
    printf("selected continuation:%s\n",text.c_str());
}
}
