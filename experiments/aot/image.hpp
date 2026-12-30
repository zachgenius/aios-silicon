#pragma once
#include "../qwen/metal.hpp"
#ifdef AOT_VM
#ifdef AOT_SPLIT
#include "score_split.hpp"
#else
#include "score.hpp"
#endif
#endif

namespace qaot {
using namespace qgpu;
using namespace std;

struct Image {
    using Buffer=id<MTLBuffer>;
    using Pipe=id<MTLComputePipelineState>;
    id<MTLDevice> gpu=MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue=[gpu newCommandQueue];
    vector<Buffer> images;
    vector<size_t> bases;
    Buffer arena,cache,logits,partials,chosen;
    Replay replay;
    // Indirect commands need their pipelines alive through the last playback.
    Pipe pipes[size(aot::kernels)];

    explicit Image(const string& path,bool debug=false) {
        static_assert(aot::commitIndex+1==size(aot::program) &&
                      aot::program[aot::commitIndex].a==size(aot::program));
        require(queue && [gpu.name isEqual:@"Apple M3 Max"],"image requires Apple M3 Max");
        NSError* err=nil;
        auto lib=[gpu newLibraryWithURL:artifact(path,"qwen.metallib") error:&err];
        auto desc=[MTLBinaryArchiveDescriptor new];
        desc.url=artifact(path,"qwen.archive");
        auto arc=[gpu newBinaryArchiveWithDescriptor:desc error:&err];
        require(lib && arc,"invalid archive or library");
        auto load=[&](NSString* name)->Pipe {
            NSError* pipeError=nil;
            auto d=[MTLComputePipelineDescriptor new];
            auto f=[lib newFunctionWithName:name];
            require(f!=nil,"missing entry");
            d.computeFunction=f;
            d.supportIndirectCommandBuffers=YES;
            d.binaryArchives=@[arc];
            auto p=[gpu newComputePipelineStateWithDescriptor:d options:MTLPipelineOptionFailOnBinaryArchiveMiss
                                                   reflection:nil error:&pipeError];
            require(p && p.threadExecutionWidth==32 && p.maxTotalThreadsPerThreadgroup>=128,"archive miss or ABI");
            return p;
        };
        for (unsigned i=0;i<size(pipes);++i)
            pipes[i]=load([NSString stringWithUTF8String:aot::kernels[i]]);
        auto segment=[&](const char* name,size_t base,size_t length,const char* sha) {
            @autoreleasepool {
                auto data=verified(path+"/"+name,length,sha);
                auto b=[gpu newBufferWithBytes:data.bytes length:data.length options:MTLResourceStorageModeShared];
                require(b!=nil,"weights");
                images.push_back(b);
                bases.push_back(base);
            }
        };
#ifdef AIOS_QWEN_8B
        for (auto s:compiled::segments) segment(s.name,s.base,s.length,s.sha);
#else
        segment(compiled::weightFile,0,compiled::bytes,compiled::sha);
#endif
        auto alloc=[&](size_t bytes,bool shared=false) {
            auto b=[gpu newBufferWithLength:bytes options:shared?MTLResourceStorageModeShared:MTLResourceStorageModePrivate];
            require(b!=nil,"allocation");
            return b;
        };
        arena=alloc(aot::arenaBytes);
        cache=alloc(aot::cacheBytes);
        logits=alloc(aot::vocab*sizeof(float));
        partials=alloc(aot::tiles*sizeof(unsigned));
        chosen=alloc(sizeof(unsigned),true);
#ifndef AOT_VM
        recordStep(replay,debug);
#else
        require(!debug,"VM score tapes do not capture generation");
#endif
        fprintf(stderr,"compiled gpu=%s archive_hits=%zu ops=%u prefix=%u arena=%u KV=%u\n",
                gpu.name.UTF8String,size(pipes),unsigned(size(aot::program)),aot::prefix,aot::arenaBytes,aot::cacheBytes);
    }

    void recordStep(Replay& r,bool debug=false,Pipe score=nil,Buffer program=nil,Buffer state=nil) {
#ifdef AOT_VM
        const unsigned count=score?aot::compactCount:aot::scoreCount;
#else
        constexpr unsigned count=size(aot::program);
#endif
        r.allocatePlan(gpu,debug,aot::prefix,count,aot::outputs);
        Buffer buffers[aot::bufferCount]={};
        buffers[aot::bufArena]=arena;
        buffers[aot::bufCache]=cache;
        buffers[aot::bufTape]=r.tape;
        buffers[aot::bufLogits]=logits;
        buffers[aot::bufPartials]=partials;
        buffers[aot::bufChosen]=chosen;
        buffers[aot::bufRanges]=r.ranges;
        buffers[aot::bufCapture]=r.capture;
        buffers[aot::bufProgram]=program;
        buffers[aot::bufState]=state;
        for (unsigned j=0;j<count;++j) {
#ifdef AOT_VM
            const auto& op=score && j+1==count?aot::score4:aot::program[j];
#else
            const auto& op=aot::program[j];
#endif
            require(op.pipe<size(pipes) || (op.pipe==size(pipes) && score && program && state),"pipeline ordinal");
            auto arg=[&](unsigned i) {
                auto a=op.args[i];
                if (a.buffer==aot::bufWeights) {
                    size_t slot=upper_bound(bases.begin(),bases.end(),a.offset)-bases.begin()-1;
                    require(slot<images.size() && a.offset-bases[slot]<images[slot].length,"weight span");
                    return Replay::Binding{images[slot],a.offset-bases[slot]};
                }
                require(a.buffer<size(buffers) && (a.buffer==aot::bufNil || a.offset<buffers[a.buffer].length),"binding");
                return Replay::Binding{buffers[a.buffer],a.offset};
            };
            r.record(op.pipe==size(pipes)?score:pipes[op.pipe],op.groups,op.threads,{arg(0),arg(1),arg(2),arg(3),arg(4)},op.a,op.b);
        }
        require(r.cursor==count,"command count");
#ifdef AOT_VM
        r.scoreCommands=r.cursor;
#else
        r.scoreCommands=aot::scoreCount;
#endif
    }

    void bindReplay(id<MTLComputeCommandEncoder> e,Replay& r) {
        for (auto b:images) [e useResource:b usage:MTLResourceUsageRead];
        [e useResource:r.constants usage:MTLResourceUsageRead];
        id<MTLResource> rw[]={arena,cache,r.tape,logits,partials,chosen,r.ranges,r.capture};
        [e useResources:rw count:size(rw) usage:MTLResourceUsageRead|MTLResourceUsageWrite];
    }

#ifndef AOT_VM
    Tokens run(const Tokens& ids,unsigned limit,bool capture=false,unsigned force=0) {
        auto& r=replay;
        admit(ids,limit);
        require(!capture || r.capture.length==aot::outputs*V*sizeof(float),"capture allocation");
        r.reset(ids,limit,capture);
        if (force) {
            require(eos(force) && ids.size()==1,"test stop");
            static_cast<Tape*>(r.tape.contents)->pos=1;
            *static_cast<unsigned*>(chosen.contents)=force;
            static_cast<MTLIndirectCommandBufferExecutionRange*>(r.ranges.contents)[0]=
                MTLIndirectCommandBufferExecutionRangeMake(aot::commitIndex,1);
        }
        auto cmd=[queue commandBuffer];
        auto e=[cmd computeCommandEncoder];
        require(e!=nil,"encoder");
        bindReplay(e,r);
        for (size_t i=1;i<ids.size();++i)
            [e executeCommandsInBuffer:r.program withRange:NSMakeRange(0,aot::prefix)];
        for (unsigned i=0;i<limit;++i)
            [e executeCommandsInBuffer:r.program indirectBuffer:r.ranges indirectBufferOffset:i*sizeof(MTLIndirectCommandBufferExecutionRange)];
        [e endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        if (cmd.status!=MTLCommandBufferStatusCompleted) NSLog(@"%@",cmd.error);
        require(cmd.status==MTLCommandBufferStatusCompleted,"GPU failure");
        if (force) {
            auto& t=r.state();
            require(t.count==1 && t.reason==1 && t.ids[1]==force && t.pos==1,"immediate EOS");
            return {force};
        }
        r.validate(ids,limit);
        auto& t=r.state();
        return Tokens(t.ids+t.prefix,t.ids+t.prefix+t.count);
    }
#endif
};
}
