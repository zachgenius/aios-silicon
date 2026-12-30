#pragma once
// Native request mode. The linked graphs share read-only constants, reuse
// temporary space and translate their cache bases to the same stream bank.
namespace batch {
#ifndef AIOS_WINDOW
static_assert(contextLimit<=64,"wide captures require the separate window protocol");
#endif
constexpr size_t base=max(stateBase,pp::stateBase);
constexpr size_t bytes=base+2*stateStride;
static_assert(contextLimit==pp::contextLimit && stateStride==pp::stateStride);
static_assert(weights==pp::weights && bytes<=size_t(6)<<30);
static_assert(outputs[0].n==pp::outputs[0].n);
constexpr unsigned vocab=outputs[0].n/4;
using Clock=chrono::steady_clock;
using Pipes=vector<id<MTLComputePipelineState>>;

static double ms(Clock::time_point a,Clock::time_point b) {
    return chrono::duration<double,milli>(b-a).count();
}

struct Request {
    uint32_t stream,n,limit,eos;
    uint32_t ids[64];
    void read() {
        check(fread(this,4,4,stdin)==4,"incomplete request");
        check(stream<2 && n && n<=contextLimit && limit && limit<=64 &&
              n+limit-1<=contextLimit && (eos==UINT32_MAX || eos<vocab),"request bounds");
        check(fread(ids,4,n,stdin)==n,"incomplete prompt");
        for(unsigned j=0;j<n;j++) check(ids[j]<vocab,"token out of range");
    }
};

static void encode(id<MTLComputeCommandEncoder> e,id<MTLBuffer> data,id<MTLBuffer> status,
                   const Pipes& pipes,bool prompt,unsigned stream,size_t limit=SIZE_MAX) {
    const Call* program=prompt?pp::calls:calls;
    size_t count=min(limit,prompt?size(pp::calls):size(calls));
    size_t origin=prompt?pp::stateBase:stateBase;
    [e setBuffer:status offset:0 atIndex:5];
    for(size_t i=0;i<count;i++) {
        auto h=program[i];
        for(auto& off:h.off) if(off>=origin) off+=base-origin+stream*stateStride;
        auto p=pipes[h.kernel];
        [e setComputePipelineState:p];
        for(unsigned j=0;j<h.count;j++) [e setBuffer:data offset:h.off[j] atIndex:j];
        [e setBuffer:data offset:h.off[4] atIndex:4];
        [e dispatchThreads:MTLSizeMake(h.threads,1,1)
            threadsPerThreadgroup:MTLSizeMake(min<NSUInteger>(128,p.maxTotalThreadsPerThreadgroup),1,1)];
    }
}

static void fill(unsigned char* m,const Request& r,unsigned pos,unsigned token,bool prompt) {
    auto io=prompt?pp::inputs:inputs;
    unsigned rows=prompt?AIOS_PREFILL:1;
    auto ids=reinterpret_cast<int64_t*>(m+io[0].off);
    auto positions=reinterpret_cast<int64_t*>(m+io[1].off);
    auto mask=reinterpret_cast<float*>(m+io[2].off);
    for(unsigned i=0;i<rows;i++) {
        ids[i]=prompt?r.ids[i]:token;
        positions[i]=pos+i;
        for(unsigned j=0;j<contextLimit;j++) mask[i*contextLimit+j]=j<=pos+i?0.0f:-FLT_MAX;
    }
}

static void respond(const Request& r,const vector<unsigned>& out,double first,double total,
                    double gpu,unsigned submits) {
    printf("%u %u %u %.6f %.6f %.6f",unsigned(out.size()),unsigned(out.back()==r.eos),
           submits,first,total,gpu);
    for(auto id:out)printf(" %u",id);
    puts("");
    fflush(stdout);
}

static void host(const Request& r,id<MTLCommandQueue> queue,id<MTLBuffer> data,
                 id<MTLBuffer> status,const Pipes& step,const Pipes& pre,bool capture) {
    auto m=static_cast<unsigned char*>(data.contents);
    auto err=static_cast<unsigned*>(status.contents);
    vector<unsigned> out;
    unsigned pos=0,submits=0;
    double gpu=0,first=0;
    auto start=Clock::now();
    memset(m+base+r.stream*stateStride,0,stateStride);
    *err=0;
    while(out.size()<r.limit) @autoreleasepool {
        bool prompt=pos==0 && r.n>=AIOS_PREFILL;
        fill(m,r,pos,pos<r.n?r.ids[pos]:out.back(),prompt);
        auto cmd=[queue commandBuffer];
        auto e=[cmd computeCommandEncoder];
        check(e!=nil,"batch encoder");
        encode(e,data,status,prompt?pre:step,prompt,r.stream);
        [e endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        check(cmd.status==MTLCommandBufferStatusCompleted && !*err,"batch execution");
        gpu+=1000*(cmd.GPUEndTime-cmd.GPUStartTime);
        submits++;
        pos+=prompt?AIOS_PREFILL:1;
        if(pos<r.n) continue;
        auto s=reinterpret_cast<const float*>(m+(prompt?pp::outputs:outputs)[0].off);
        unsigned best=0;
        for(unsigned j=0;j<vocab;++j) {
            check(isfinite(s[j]),"invalid logit");
            if(s[j]>s[best]) best=j;
        }
        out.push_back(best);
        if(out.size()==1) first=ms(start,Clock::now());
        if(capture) check(fwrite(s,4,vocab,stdout)==vocab,"capture");
        if(best==r.eos) break;
    }
    double total=ms(start,Clock::now());
    if(!capture) respond(r,out,first,total,gpu,submits);
    else fflush(stdout);
}

#include "replay.hpp"

static int serve(string mode,id<MTLDevice> device,id<MTLCommandQueue> queue,
                 id<MTLBuffer> data,id<MTLBuffer> status,const Pipes& step,const filesystem::path& root) {
#ifdef AIOS_STEP_REPLAY
    const Pipes& pre=step;
#elif defined(AIOS_GRAPH_ARCHIVE)
    Pipes pre;
    for(unsigned j=0;j<pp::pipelines;j++)
        pre.push_back(strictPipe(device,root,"prefill"+to_string(j),128));
#else
    auto pre=library(device,pp::metalSource,pp::pipelines,pp::needsSimd);
#endif
    unique_ptr<Replay> replay;
    bool needsReplay=mode=="replay" || mode=="paired";
#ifdef AIOS_PROMPT_CALLS
    needsReplay=needsReplay || mode=="pruned" || mode=="pruned_pair";
#endif
    if(needsReplay) replay=make_unique<Replay>(device,data,status,step,root);
    unsigned jobs=0;
    while(true) @autoreleasepool {
        int c=getchar();
        if(c==EOF) break;
        check(jobs<64 && ungetc(c,stdin)!=EOF,"request limit");
        Request r{};
        r.read();
#ifdef AIOS_PROMPT_CALLS
        if(mode=="pruned" || mode=="pruned_pair") {
            if(mode=="pruned_pair" && jobs%2==0) replay->run(r,queue,data,status,step,pre);
            replay->run(r,queue,data,status,step,pre,true);
            if(mode=="pruned_pair" && jobs%2) replay->run(r,queue,data,status,step,pre);
        } else
#endif
        if(mode=="paired") {
            // Time both paths on the same request and alternate the first path.
            if(jobs%2==0) host(r,queue,data,status,step,pre,false);
            replay->run(r,queue,data,status,step,pre);
            if(jobs%2) host(r,queue,data,status,step,pre,false);
        } else if(replay) replay->run(r,queue,data,status,step,pre);
        else host(r,queue,data,status,step,pre,mode=="scores");
        jobs++;
    }
    check(jobs && !ferror(stdin),"missing input");
    fprintf(stderr,"requests=%u mode=%s\n",jobs,mode.c_str());
    return 0;
}
}
