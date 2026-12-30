#pragma once
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../tiny/tokenizer.hpp"
#include <chrono>
#include <span>

namespace engine {
using namespace tiny;
using Clock = std::chrono::steady_clock;

inline void require(bool ok, const char *detail) {
    if (!ok) throw std::runtime_error(detail);
}

enum class Stop : uint32_t { more, eos, length };
struct Window { uint32_t promptLen, first, end, limit, stopEnabled; };
struct Progress { uint32_t produced; Stop reason; };
static_assert(sizeof(Window)==20 && sizeof(Progress)==8);

struct Request {
    Tokens prompt;
    unsigned limit=64;
    unsigned interval=64;
    bool firstOnly=false;  // emit one ID before using the normal interval
    bool stopEnabled=true;

    void validate() const {
        if (prompt.empty() || prompt.size()>context || prompt.front()!=1 ||
            std::any_of(prompt.begin(),prompt.end(),[](auto id){return id>=vocab;}))
            throw std::invalid_argument("invalid prompt (expected BOS and in-vocabulary IDs)");
        // The final selected token needs no KV row.
        if (!limit || limit>context-prompt.size()+1 || !interval || interval>context)
            throw std::invalid_argument("invalid interval or request exceeds the 512-position context");
    }
};

struct Result {
    Tokens ids;
    Stop reason=Stop::more;
    unsigned submissions=0;
    double firstMs=0, totalMs=0, gpuMs=0, maxGapMs=0;
};

class Engine {
    id<MTLDevice> gpu;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> pipe;
    id<MTLBuffer> weights, cache, logits, ids, prompt, status;

    double submit(const Window& window) {
        @autoreleasepool {
            auto cmd=[queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            require(enc!=nil,"cannot create Metal encoder");
            [enc setComputePipelineState:pipe];
            [enc setBuffer:weights offset:0 atIndex:0];
            [enc setBuffer:cache offset:0 atIndex:1];
            [enc setBuffer:logits offset:0 atIndex:2];
            [enc setBuffer:ids offset:0 atIndex:3];
            [enc setBytes:&window length:sizeof(window) atIndex:4];
            [enc setBuffer:prompt offset:0 atIndex:5];
            [enc setBuffer:status offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(dim,1,1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status!=MTLCommandBufferStatusCompleted) {
                NSLog(@"%@",cmd.error);
                throw std::runtime_error("GPU command failed");
            }
            return (cmd.GPUEndTime-cmd.GPUStartTime)*1e3;
        }
    }

public:
    Engine(const Weights& w, id<MTLDevice> device, id<MTLComputePipelineState> pipeline)
        : gpu(device), pipe(pipeline) {
        require(pipe && pipe.maxTotalThreadsPerThreadgroup>=dim,"unsupported decode pipeline");
        queue=[gpu newCommandQueue];
        auto shared=MTLResourceStorageModeShared;
        weights=[gpu newBufferWithBytes:&w length:sizeof(w) options:shared];
        cache=[gpu newBufferWithLength:layers*2*context*kv*sizeof(float) options:MTLResourceStorageModePrivate];
        logits=[gpu newBufferWithLength:context*vocab*sizeof(float) options:shared];
        ids=[gpu newBufferWithLength:context*sizeof(unsigned) options:shared];
        prompt=[gpu newBufferWithLength:context*sizeof(unsigned) options:shared];
        status=[gpu newBufferWithLength:sizeof(Progress) options:shared];
        require(queue && weights && cache && logits && ids && prompt && status,"Metal allocation failed");
    }
    Engine(const Engine&)=delete;
    Engine& operator=(const Engine&)=delete;

    // Synchronous, sequential ownership. Consumers receive only this request's new IDs.
    using Sink = void (*)(std::span<const unsigned>,void*);
    Result generate(const Request& r, Sink sink=nullptr, void* user=nullptr) {
        r.validate();
        Result out;
        out.ids.reserve(r.limit);
        auto output=static_cast<unsigned*>(ids.contents);
        auto progress=static_cast<Progress*>(status.contents);
        std::fill_n(output,context,~0u);
        std::fill_n(static_cast<float*>(logits.contents),context*vocab,NAN);
        auto begin=Clock::now(), previous=begin;
        std::copy(r.prompt.begin(),r.prompt.end(),static_cast<unsigned*>(prompt.contents));
        while (out.reason==Stop::more) {
            unsigned first=out.ids.size();
            unsigned end=std::min(r.limit,first+((!first && r.firstOnly) ? 1u : r.interval));
            *progress={0,Stop::more};
            out.gpuMs+=submit({unsigned(r.prompt.size()),first,end,r.limit,r.stopEnabled});
            ++out.submissions;
            unsigned n=progress->produced;
            require(n>first && n<=end,"invalid GPU progress");
            out.reason=progress->reason;
            require(std::all_of(output+first,output+n,[](unsigned id){return id<vocab;}),"invalid GPU ID");
            bool stop=r.stopEnabled && (output[n-1]==1 || output[n-1]==2);
            require(out.reason==(stop ? Stop::eos : n==r.limit ? Stop::length : Stop::more)
                    && (stop || n==end),"invalid GPU stop metadata");
            out.ids.insert(out.ids.end(),output+first,output+n);
            auto visible=Clock::now();
            double gap=std::chrono::duration<double,std::milli>(visible-previous).count();
            if (!first) out.firstMs=gap;
            else out.maxGapMs=std::max(out.maxGapMs,gap);
            previous=visible;
            if (sink) sink({output+first,n-first},user);
        }
        out.totalMs=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
        return out;
    }

    // Test instrumentation, valid until the next request.
    const float* debugLogits() const { return static_cast<float*>(logits.contents); }
    void checkTail(size_t n) const {
        for (size_t t=n;t<context;++t) {
            require(static_cast<unsigned*>(ids.contents)[t]==~0u,"write past generated IDs");
            for (int j=0;j<vocab;++j) require(std::isnan(debugLogits()[t*vocab+j]),"write past logits");
        }
    }
};
}
