#pragma once
// Included inside namespace batch. Only the generated step is replayed.
// One fixed prompt dispatch sequence primes the cache and first token.
struct Tape {
    unsigned n,limit,eos,seen,count,enabled,vocabSize,capacity,commands;
    unsigned prompt[64],output[64];
};
static_assert(sizeof(Tape)==(9+128)*4);
static constexpr auto controlSource=R"MSL(
#include <metal_stdlib>
using namespace metal;
struct Tape {
    uint n,limit,eos,seen,count,enabled,vocabSize,capacity,commands;
    uint prompt[64],output[64];
};

kernel void choose(device const float* scores [[buffer(0)]],device Tape* t [[buffer(1)]],
                   device atomic_uint* err [[buffer(2)]],uint i [[thread_index_in_threadgroup]]) {
    if(t->seen<t->n) return;
    threadgroup float maxima[256];
    threadgroup uint ids[256];
    float top=-INFINITY;
    uint id=0;
    for(uint j=i;j<t->vocabSize;j+=256) {
        float f=scores[j];
        if(!isfinite(f))atomic_store_explicit(err,1u,memory_order_relaxed);
        if(f>top){top=f;id=j;}
    }
    maxima[i]=top;
    ids[i]=id;
    for(uint s=128;s;s/=2) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if(i<s && (maxima[i+s]>maxima[i] || (maxima[i+s]==maxima[i] && ids[i+s]<ids[i]))) {
            maxima[i]=maxima[i+s];
            ids[i]=ids[i+s];
        }
    }
    if(i==0 && t->count<t->limit) {
        t->output[t->count]=ids[0];
        t->count++;
    }
}

// This separate dispatch permits score storage to overlap next-step inputs.
kernel void advance(device Tape* t [[buffer(0)]],device uint2* ranges [[buffer(1)]],
                    device long* token [[buffer(2)]],device long* position [[buffer(3)]],
                    device float* mask [[buffer(4)]]) {
    uint n=t->count;
    if(n==t->limit || (n && t->output[n-1]==t->eos) || t->seen>=t->capacity)return;
    uint p=t->seen;
    *token=p<t->n?t->prompt[p]:t->output[n-1];
    *position=p;
    for(uint j=0;j<t->capacity;j++) mask[j]=j<=p?0.0f:-FLT_MAX;
    t->seen=p+1;
    ranges[t->enabled]=uint2(0,t->commands);
    t->enabled++;
}
)MSL";

#ifndef AIOS_TAPE_ONLY
struct Replay {
    using Buffer=id<MTLBuffer>;
    using Pipe=id<MTLComputePipelineState>;
    using Range=MTLIndirectCommandBufferExecutionRange;
    static_assert(sizeof(Range)==8);
    static constexpr unsigned commands=size(calls)+2;
    Buffer tape,ranges;
    Pipe choose,advance;
    id<MTLIndirectCommandBuffer> programs[2];

    Replay(id<MTLDevice> device,Buffer data,Buffer status,const Pipes& step,const filesystem::path& root) {
#ifdef AIOS_GRAPH_ARCHIVE
        choose=strictPipe(device,root,"choose",256,true);
        advance=strictPipe(device,root,"advance",256,true);
#else
        NSError* error=nil;
        auto options=[MTLCompileOptions new];
        options.mathMode=MTLMathModeSafe;
        auto lib=[device newLibraryWithSource:[NSString stringWithUTF8String:controlSource]
                                     options:options error:&error];
        if(!lib) NSLog(@"%@",error);
        check(lib!=nil,"control shader");
        auto pipeline=[&](NSString* name)->Pipe {
            auto d=[MTLComputePipelineDescriptor new];
            d.computeFunction=[lib newFunctionWithName:name];
            d.supportIndirectCommandBuffers=YES;
            NSError* err=nil;
            auto p=[device newComputePipelineStateWithDescriptor:d options:0 reflection:nil error:&err];
            check(p && p.supportIndirectCommandBuffers && p.maxTotalThreadsPerThreadgroup>=256,"control pipeline");
            return p;
        };
        choose=pipeline(@"choose");
        advance=pipeline(@"advance");
#endif
        tape=[device newBufferWithLength:sizeof(Tape) options:MTLResourceStorageModeShared];
        ranges=[device newBufferWithLength:64*sizeof(Range) options:MTLResourceStorageModeShared];
        check(tape && ranges,"control memory");
        auto desc=[MTLIndirectCommandBufferDescriptor new];
        desc.commandTypes=MTLIndirectCommandTypeConcurrentDispatch;
        desc.inheritBuffers=NO;
        desc.inheritPipelineState=NO;
        desc.maxKernelBufferBindCount=6;
        for(unsigned stream=0;stream<2;stream++) {
            auto program=[device newIndirectCommandBufferWithDescriptor:desc maxCommandCount:commands options:0];
            check(program!=nil,"indirect commands");
            programs[stream]=program;
            unsigned cursor=0;
            auto op=[&](Pipe p)->id<MTLIndirectComputeCommand> {
                auto c=[program indirectComputeCommandAtIndex:cursor++];
                check(c && p.supportIndirectCommandBuffers,"missing replay support");
                [c setComputePipelineState:p];
                [c setBarrier];
                return c;
            };
            for(auto h:calls) {
                auto p=step[h.kernel];
                auto c=op(p);
                for(auto& off:h.off) if(off>=stateBase) off+=base-stateBase+stream*stateStride;
                for(unsigned j=0;j<h.count;j++) [c setKernelBuffer:data offset:h.off[j] atIndex:j];
                [c setKernelBuffer:data offset:h.off[4] atIndex:4];
                [c setKernelBuffer:status offset:0 atIndex:5];
                [c concurrentDispatchThreads:MTLSizeMake(h.threads,1,1)
                    threadsPerThreadgroup:MTLSizeMake(min<NSUInteger>(128,p.maxTotalThreadsPerThreadgroup),1,1)];
            }
            auto pick=op(choose);
            [pick setKernelBuffer:data offset:outputs[0].off atIndex:0];
            [pick setKernelBuffer:tape offset:0 atIndex:1];
            [pick setKernelBuffer:status offset:0 atIndex:2];
            [pick concurrentDispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
            auto next=op(advance);
            [next setKernelBuffer:tape offset:0 atIndex:0];
            [next setKernelBuffer:ranges offset:0 atIndex:1];
            for(unsigned j=0;j<3;j++) [next setKernelBuffer:data offset:inputs[j].off atIndex:j+2];
            [next concurrentDispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
            check(cursor==commands,"record count");
        }
    }

    void run(const Request& r,id<MTLCommandQueue> queue,Buffer data,Buffer status,
             const Pipes& step,const Pipes& pre,bool prune=false) {
        auto start=Clock::now();
        auto m=static_cast<unsigned char*>(data.contents);
        auto err=static_cast<unsigned*>(status.contents);
        memset(m+base+r.stream*stateStride,0,stateStride);
        *err=0;
        bool prompt=r.n>=AIOS_PREFILL;
        unsigned rows=prompt?AIOS_PREFILL:1;
        fill(m,r,0,r.ids[0],prompt);
        auto t=static_cast<Tape*>(tape.contents);
        *t=Tape{r.n,r.limit,r.eos,rows,0,0,vocab,contextLimit,commands,{},{}};
        copy_n(r.ids,r.n,t->prompt);
        fill_n(t->output,64,UINT32_MAX);
        auto list=static_cast<Range*>(ranges.contents);
        fill_n(list,64,MTLIndirectCommandBufferExecutionRangeMake(0,0));
        auto cmd=[queue commandBuffer];
        auto e=[cmd computeCommandEncoder];
        check(e!=nil,"replay encoder");
        id<MTLResource> rw[]={data,status,tape,ranges};
        [e useResources:rw count:4 usage:MTLResourceUsageRead|MTLResourceUsageWrite];
        size_t first=SIZE_MAX;
#ifdef AIOS_PROMPT_CALLS
        static_assert(AIOS_PREFILL==1 && AIOS_PROMPT_CALLS>0 && AIOS_PROMPT_CALLS<size(calls));
        if(prune && r.n>1) first=AIOS_PROMPT_CALLS;
#endif
        encode(e,data,status,prompt?pre:step,prompt,r.stream,first);
        [e setComputePipelineState:choose];
        [e setBuffer:data offset:(prompt?pp::outputs:outputs)[0].off atIndex:0];
        [e setBuffer:tape offset:0 atIndex:1];
        [e setBuffer:status offset:0 atIndex:2];
        [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        [e setComputePipelineState:advance];
        [e setBuffer:tape offset:0 atIndex:0];
        [e setBuffer:ranges offset:0 atIndex:1];
        for(unsigned j=0;j<3;j++) [e setBuffer:data offset:inputs[j].off atIndex:j+2];
        [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        for(unsigned i=0;i<r.n-rows+r.limit-1;i++) {
#ifdef AIOS_PROMPT_CALLS
            // These positions consume known input. EOS cannot fire until the
            // final prompt token. Run the prefix and advance, omitting choose.
            if(prune && rows+i+1<r.n) {
                [e executeCommandsInBuffer:programs[r.stream] withRange:NSMakeRange(0,AIOS_PROMPT_CALLS)];
                [e executeCommandsInBuffer:programs[r.stream] withRange:NSMakeRange(commands-1,1)];
                continue;
            }
#endif
            [e executeCommandsInBuffer:programs[r.stream] indirectBuffer:ranges indirectBufferOffset:i*sizeof(Range)];
        }
        [e endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if(cmd.status!=MTLCommandBufferStatusCompleted) NSLog(@"%@",cmd.error);
        check(cmd.status==MTLCommandBufferStatusCompleted && !*err,"replay execution");
        check(t->count && t->count<=r.limit && t->seen==r.n+t->count-1 && t->enabled==t->seen-rows,
              "replay cursor");
        vector<unsigned> out(t->output,t->output+t->count);
        check(out.size()==r.limit || out.back()==r.eos,"short generation");
        for(unsigned j=0;j<64;j++) {
            check(!list[j].location && list[j].length==(j<t->enabled?commands:0),"replay range");
            check(j<t->count ? (t->output[j]<vocab && (j+1==t->count || t->output[j]!=r.eos))
                             : t->output[j]==UINT32_MAX,"output beyond stop");
        }
        double total=ms(start,Clock::now());
        respond(r,out,total,total,1000*(cmd.GPUEndTime-cmd.GPUStartTime),1);
#if defined(AIOS_AUDIT_CACHE) && defined(AIOS_STEP_REPLAY)
        check(fwrite(m+outputs[0].off,1,outputs[0].n,stdout)==outputs[0].n,"replay scores");
        check(fwrite(m+base+r.stream*stateStride,1,stateStride,stdout)==stateStride,"replay cache");
#endif
    }
};
#endif
