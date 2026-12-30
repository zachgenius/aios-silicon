#pragma once
#import <Metal/Metal.h>
#import <CommonCrypto/CommonDigest.h>
#include "packed.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef AIOS_AOT
#ifdef AOT_SPLIT
#include "schedule_split.hpp"
#else
#include "schedule.hpp"
#endif
#elif defined(AIOS_QWEN_8B)
#error The 8B Metal backend requires the generated profile
#endif

namespace qgpu {
using Clock=std::chrono::steady_clock;
using Tokens=std::vector<unsigned>;
#ifdef AIOS_AOT
constexpr unsigned D=aot::width,V=aot::vocab,L=aot::layers,C=aot::positions,Tiles=aot::tiles;
static_assert(compiled::bits==16 && compiled::embedStride==D*sizeof(uint16_t));
static_assert(aot::cacheBytes==L*C*2*aot::kvHeads*aot::headDim*sizeof(float));
#else
constexpr unsigned D=1024,V=151936,L=28,C=128,Tiles=(V+1023)/1024;
#endif
inline void require(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(message);
}
inline bool eos(unsigned id) { return id==151645 || id==151643; }
inline void admit(const Tokens& prompt,unsigned count) {
    require(!prompt.empty() && count>=1 && count<=64 && prompt.size()<=C-count,
            "need a nonempty prompt, 1..64 new tokens and at most 128 total");
    for (auto id:prompt) require(id<151669,"undefined prompt ID");
}

inline NSData* verified(const std::string& path,size_t length,const char* expected) {
    auto data=[NSData dataWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]
                                    options:NSDataReadingMappedIfSafe error:nil];
    require(data && data.length==length && length<=UINT32_MAX,"missing file or invalid image length");
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256(data.bytes,CC_LONG(length),hash);
    const char *hex="0123456789abcdef";
    for (unsigned j=0;j<sizeof(hash);++j)
        require(expected[2*j]==hex[hash[j]>>4] && expected[2*j+1]==hex[hash[j]&15],
                "SHA256 mismatch");
    return data;
}

struct Stats {
    Tokens output;
    double firstMs=0,totalMs=0,gpuMs=0;
    unsigned submissions=0,waits=0,steps=0;
};

inline NSURL* artifact(const std::string& image,const char* file) {
    return [NSURL fileURLWithPath:[NSString stringWithUTF8String:(image+"/"+file).c_str()]];
}

static_assert(compiled::bits==16 || compiled::bits==8 || compiled::bits==4);
constexpr bool packed=compiled::bits!=16;
namespace blocks=qref::blocks;
static_assert(!blocks::mixed || (packed && blocks::mask<31 &&
              bool(blocks::mask&blocks::Tied)==(compiled::bits==8)));
inline NSString* otherProjection() {
    return compiled::bits==8 ? @"project_q4" : @"project_q8";
}
inline NSString* matrixKernel(NSString* name) {
    return packed ? [name stringByAppendingFormat:@"_q%u",compiled::bits] : name;
}

inline void exportArchive(const std::string& image) {
    auto gpu=MTLCreateSystemDefaultDevice();
    require(gpu!=nil,"no visible Metal GPU");
    NSError* err=nil;
    auto source=[NSString stringWithContentsOfFile:@"experiments/qwen/qwen.metal"
                                          encoding:NSUTF8StringEncoding error:&err];
    require(source!=nil,"missing Qwen shader");
    auto opts=[MTLCompileOptions new];
    opts.mathMode=MTLMathModeSafe;
#ifdef AIOS_AOT
    opts.preprocessorMacros=@{@"Q_BITS":@(compiled::bits),@"Q_MIXED":@0,
        @"Q_WIDTH":@(D),@"Q_HEADS":@(aot::heads),@"Q_FF":@(aot::ff),
        @"Q_KV_HEADS":@(aot::kvHeads),@"Q_HEAD_DIM":@(aot::headDim),
        @"Q_POSITIONS":@(C),@"Q_VOCAB":@(V),@"Q_TILE":@(aot::tile)};
    printf("Metal profile width=%u heads=%u ff=%u KV=%u positions=%u vocab=%u tile=%u\n",
           D,aot::heads,aot::ff,aot::kvHeads*aot::headDim,C,V,aot::tile);
#else
    opts.preprocessorMacros=@{@"Q_BITS":@(compiled::bits),@"Q_MIXED":@(unsigned(blocks::mixed))};
#endif
    auto lib=[gpu newLibraryWithSource:source options:opts error:&err];
    if (!lib) { NSLog(@"%@",err); throw std::runtime_error("Qwen Metal compile failed"); }
    auto arc=[gpu newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&err];
    require(arc && lib.functionNames.count==(packed ? 13u+blocks::mixed : 16u),"archive setup failed");
    for (NSString* name in lib.functionNames) {
        auto desc=[MTLComputePipelineDescriptor new];
        auto function=[lib newFunctionWithName:name];
        require(function!=nil,"missing kernel");
        desc.computeFunction=function;
        bool replay=[name hasPrefix:@"replay_"] || [name isEqual:@"advance"] || [name isEqual:@"record_id"];
        if (!replay) require([arc addComputePipelineFunctionsWithDescriptor:desc error:&err],"cannot archive kernel");
        if (replay || (blocks::mixed && [name isEqual:otherProjection()]) ||
            [@[@"rms",matrixKernel(@"project"),@"swiglu",@"select_id"] containsObject:name]) {
            desc.supportIndirectCommandBuffers=YES;
            require([arc addComputePipelineFunctionsWithDescriptor:desc error:&err],"cannot archive ICB kernel");
        }
    }
    require([arc serializeToURL:artifact(image,"qwen.archive") error:&err],"archive write failed");
    if (blocks::mixed) printf("%s=%u kernels=14 direct=9 indirect=10 device=%s\n",
                              blocks::sensitivity ? "E32 archive layers" : blocks::layered ? "E31 archive layers" : "E30 archive mask",
                              blocks::layered ? L : blocks::mask,gpu.name.UTF8String);
    else if (packed) printf("E29 archive bits=%u kernels=13 direct=8 indirect=9 device=%s\n",
                       compiled::bits,gpu.name.UTF8String);
    else printf("E20 compiled 16 Metal kernels (8 direct, 12 indirect pipelines) for %s\n",gpu.name.UTF8String);
}

}
#include "replay.hpp"
#ifndef AIOS_QWEN_8B
namespace qgpu {

enum class Gate { Preferred, Generic, Fixed, Fused };
inline const char* gateName(Gate gate) {
    return gate==Gate::Generic ? "generic" : gate==Gate::Fixed ? "fixed" : "fused";
}

enum class Dot { Generic, Fixed, Pair };
inline const char* dotName(Dot dot) {
    return dot==Dot::Generic ? "generic" : dot==Dot::Fixed ? "fixed" : "pair";
}
struct Projections {
    Dot qkv=Dot::Generic;
    Dot vocab=Dot::Generic;
};

class Metal {
    using Buffer=id<MTLBuffer>;
    using Encoder=id<MTLComputeCommandEncoder>;
    using Pipe=id<MTLComputePipelineState>;
    id<MTLDevice> gpu;
    id<MTLCommandQueue> queue;
    Buffer weights,cache,x,tmp,qkv,att,ff,logits,partials,chosen,trace;
    Pipe embed,rms,project,rotate,attend,swiglu,save,selectID;
    Replay replay;
    Pipe gather,irRms,irMat,irRotate,irAttend,irSwiglu,advance,irSelect,recordID;

    Gate gate;
    Pipe irGate,irPair,alternate,irAlternate;
    static constexpr bool useOther(unsigned mask,blocks::Family family) {
        return blocks::mixed && bool(mask&family)!=bool(blocks::mask&blocks::Tied);
    }
    Pipe indirect(unsigned mask,blocks::Family family) const {
        return useOther(mask,family) ? irAlternate : irMat;
    }
    Projections projections;

    friend struct Search;
    friend struct PairRanker;
    friend struct VMDevice;
    friend struct ProjectionProbe;
    // Only the two non-residual, width-1024 sites use this selector. E27's
    // fixed gate pipeline implements exactly one such row per SIMD group.
    void recordProjection(Replay& r,Dot dot,size_t offset,unsigned rows,
                          Replay::Binding input,Replay::Binding output,unsigned mask=blocks::mask) {
        static_assert(D==1024 && V%8==0);
        require((rows==4096 || rows==V) && (dot==Dot::Generic || gate==Gate::Fixed),
                "invalid projection configuration");
        Replay::Binding matrix{weights,offset};
        if (dot==Dot::Generic) r.record(indirect(mask,rows==V ? blocks::Tied : blocks::QKV),
                                          rows/4,128,{matrix,input,output},D/4);
        else if (dot==Dot::Fixed) r.record(irGate,rows/4,128,{matrix,input,output});
        else r.record(irPair,rows/8,128,{matrix,input,output});
    }

    friend struct SweepProbe;
    friend struct GateProbe;
    void recordGate(Replay& r,blocks::Binding b,Replay::Binding input,Replay::Binding output) {
        auto matrix=Replay::Binding{weights,b.gate_up};
        if (gate==Gate::Generic)
            r.record(indirect(b.mask,blocks::GateUp),1536,128,{matrix,input,output},D/4);
        else
            r.record(irGate,gate==Gate::Fused ? 768 : 1536,128,{matrix,input,output});
        if (gate!=Gate::Fused) r.record(irSwiglu,24,128,{output});
    }

    void recordStep(bool debug=false) { recordStep(replay,debug,false); }
    void recordStep(Replay& r,bool debug,bool binary) {
        r.allocate(gpu,debug,gate==Gate::Fused);
        r.record(gather,2,128,{{weights},{x},{r.tape}});
        for (unsigned l=0;l<L;++l) {
            auto b=blocks::binding(l);
            r.record(irRms,1,32,{{x},{weights,b.input},{tmp}});
            recordProjection(r,projections.qkv,b.qkv,4096,{tmp},{qkv},b.mask);
            r.record(irRotate,24,32,{{qkv},{weights,b.qnorm},{weights,b.knorm},
                                     {cache},{r.tape}},1,l);
            r.record(irAttend,16,32,{{qkv},{cache},{att},{nil},{r.tape}},1,l);
            r.record(indirect(b.mask,blocks::Out),D/4,128,{{weights,b.out},{att},{x}},2048/4,1);
            r.record(irRms,1,32,{{x},{weights,b.post},{tmp}});
            recordGate(r,b,{tmp},{ff});
            r.record(indirect(b.mask,blocks::Down),D/4,128,{{weights,b.down},{ff},{x}},3072/4,1);
        }
        r.record(advance,1,32,{{r.tape}});
        require(r.cursor==r.prefixCommands,"wrong prefix command count");
        r.record(irRms,1,32,{{x},{weights,compiled::finalNorm},{tmp}});
        if (binary) {
            // Search owns a separate command list. Its complete legal vocabulary
            // is two adjacent rows, evaluated with the same SIMD reduction.
            require(&r!=&replay && !debug && projections.vocab==Dot::Generic,"invalid bit head");
            r.record(irMat,1,64,{{weights,15*compiled::embedStride},{tmp},{logits}},D/4);
            require(r.cursor==r.prefixCommands+2,"wrong search command count");
            return;
        }
        recordProjection(r,projections.vocab,0,V,{tmp},{logits});
        r.scoreCommands=r.cursor;
        r.record(irSelect,Tiles,32,{{logits},{chosen},{partials}},V);
        r.record(irSelect,1,32,{{logits},{partials},{chosen}},Tiles,1);
        r.record(recordID,1,128,{{r.tape},{chosen},{r.ranges},{logits},{r.capture}},r.commands());
        require(r.cursor==r.commands(),"wrong decode command count");
    }

    friend struct OperatorProbe;
    void bindReplay(Encoder e) { bindReplay(e,replay); }
    void bindReplay(Encoder e,Replay& r) {
        require(e!=nil,"no replay encoder");
        [e useResource:weights usage:MTLResourceUsageRead];
        [e useResource:r.constants usage:MTLResourceUsageRead];
        id<MTLResource> rw[]={x,tmp,qkv,cache,att,ff,logits,chosen,partials,r.tape,
                              r.ranges,r.capture};
        [e useResources:rw count:std::size(rw) usage:MTLResourceUsageRead|MTLResourceUsageWrite];
    }

    void execute(unsigned prefill,unsigned first,unsigned count,Stats& stats) {
        @autoreleasepool {
            auto cmd=[queue commandBuffer];
            auto e=[cmd computeCommandEncoder];
            bindReplay(e);
            for (unsigned i=0;i<prefill;++i)
                [e executeCommandsInBuffer:replay.program withRange:NSMakeRange(0,replay.prefixCommands)];
            for (unsigned i=first;i<first+count;++i)
                [e executeCommandsInBuffer:replay.program indirectBuffer:replay.ranges indirectBufferOffset:i*8];
            [e endEncoding];
            [cmd commit];
            ++stats.submissions;
            [cmd waitUntilCompleted];
            ++stats.waits;
            if (cmd.status!=MTLCommandBufferStatusCompleted) {
                NSLog(@"%@",cmd.error);
                throw std::runtime_error("indirect command execution failed");
            }
            stats.gpuMs+=(cmd.GPUEndTime-cmd.GPUStartTime)*1000;
        }
    }

    static void launch(Encoder e,Pipe p,unsigned groups,unsigned size=32) {
        [e setComputePipelineState:p];
        [e dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(size,1,1)];
    }
    static void params(Encoder e,unsigned a,unsigned b) {
        unsigned pair[]={a,b};
        [e setBytes:pair length:sizeof(pair) atIndex:5];
    }
    void norm(Encoder e,size_t off) {
        [e setBuffer:x offset:0 atIndex:0];
        [e setBuffer:weights offset:off atIndex:1];
        [e setBuffer:tmp offset:0 atIndex:2];
        launch(e,rms,1);
    }
    void mat(Encoder e,unsigned mask,blocks::Family family,size_t off,Buffer in,Buffer out,unsigned rows,unsigned width,bool add=false) {
        [e setBuffer:weights offset:off atIndex:0];
        [e setBuffer:in offset:0 atIndex:1];
        [e setBuffer:out offset:0 atIndex:2];
        params(e,width/4,add);
        launch(e,useOther(mask,family) ? alternate : project,rows/4,128);
    }
    void encode(Encoder e,unsigned id,unsigned pos,bool head,bool capture) {
        require(id<151669 && pos<C,"invalid GPU position or token");
        [e setBuffer:weights offset:size_t(id)*compiled::embedStride atIndex:0];
        [e setBuffer:x offset:0 atIndex:1];
        launch(e,embed,2,128);
        for (unsigned l=0;l<L;++l) {
            auto b=blocks::binding(l);
            norm(e,b.input);
            mat(e,b.mask,blocks::QKV,b.qkv,tmp,qkv,4096,D);
            [e setBuffer:qkv offset:0 atIndex:0];
            [e setBuffer:weights offset:b.qnorm atIndex:1];
            [e setBuffer:weights offset:b.knorm atIndex:2];
            [e setBuffer:cache offset:0 atIndex:3];
            params(e,pos,l);
            launch(e,rotate,24);
            [e setBuffer:cache offset:0 atIndex:1];
            [e setBuffer:att offset:0 atIndex:2];
            launch(e,attend,16);
            mat(e,b.mask,blocks::Out,b.out,att,x,D,2048,true);
            norm(e,b.post);
            mat(e,b.mask,blocks::GateUp,b.gate_up,tmp,ff,6144,D);
            [e setBuffer:ff offset:0 atIndex:0];
            launch(e,swiglu,24,128);
            mat(e,b.mask,blocks::Down,b.down,ff,x,D,3072,true);
            if (capture) {
                [e setBuffer:x offset:0 atIndex:0];
                [e setBuffer:trace offset:l*D*sizeof(float) atIndex:1];
                launch(e,save,8,128);
            }
        }
        if (!head) return;
        norm(e,compiled::finalNorm);
        mat(e,blocks::mask,blocks::Tied,0,tmp,logits,V,D);
        [e setBuffer:logits offset:0 atIndex:0];
        [e setBuffer:chosen offset:0 atIndex:1];
        [e setBuffer:partials offset:0 atIndex:2];
        params(e,V,0);
        launch(e,selectID,Tiles);
        [e setBuffer:partials offset:0 atIndex:1];
        [e setBuffer:chosen offset:0 atIndex:2];
        params(e,Tiles,1);
        launch(e,selectID,1);
    }

public:
    explicit Metal(const std::string& image,Gate mode=Gate::Preferred,Projections plan={})
        :gate(mode),projections(plan) {
        require(plan.qkv==Dot::Generic || plan.vocab==Dot::Generic,"change only one projection");
        gpu=MTLCreateSystemDefaultDevice();
        require(gpu && gpu.maxBufferLength>=compiled::bytes,"device cannot bind the full image");
        // Only this device has passed the E27 paired request comparison.
        if (gate==Gate::Preferred)
            gate=!packed && [gpu.name isEqual:@"Apple M3 Max"] ? Gate::Fixed : Gate::Generic;
        require(!packed || (gate==Gate::Generic && plan.qkv==Dot::Generic && plan.vocab==Dot::Generic),
                "BF16-only specialization");
        queue=[gpu newCommandQueue];
        require(queue!=nil,"no Metal command queue");
        @autoreleasepool {
            auto bytes=verified(image+"/"+compiled::weightFile,compiled::bytes,compiled::sha);
            weights=[gpu newBufferWithBytes:bytes.bytes length:bytes.length options:MTLResourceStorageModeShared];
            require(weights!=nil,"model allocation failed");
        }
        auto alloc=[&](size_t floats,bool shared=false) {
            Buffer b=[gpu newBufferWithLength:floats*4 options:shared?MTLResourceStorageModeShared:MTLResourceStorageModePrivate];
            require(b!=nil,"workspace allocation failed");
            return b;
        };
        cache=alloc(L*C*2048);
        x=alloc(D); tmp=alloc(D); qkv=alloc(4096); att=alloc(2048); ff=alloc(6144);
        logits=alloc(V,true); trace=alloc(D*L,true); partials=alloc(Tiles); chosen=alloc(1,true);
        NSError *err=nil;
        auto lib=[gpu newLibraryWithURL:artifact(image,"qwen.metallib") error:&err];
        require(lib!=nil,"missing Metal library");
        auto cfg=[MTLBinaryArchiveDescriptor new];
        cfg.url=artifact(image,"qwen.archive");
        auto arc=[gpu newBinaryArchiveWithDescriptor:cfg error:&err];
        require(arc!=nil,"cannot load Qwen binary archive");
        auto load=[&](NSString* name,bool indirect=false) -> Pipe {
            auto desc=[MTLComputePipelineDescriptor new];
            // Metal asserts if a nil function is assigned to a descriptor.
            auto function=[lib newFunctionWithName:name];
            require(function!=nil,"missing kernel");
            desc.computeFunction=function;
            desc.supportIndirectCommandBuffers=indirect;
            desc.binaryArchives=@[arc];
            auto p=[gpu newComputePipelineStateWithDescriptor:desc
                          options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&err];
            if (!p) NSLog(@"%@",err);
            require(p && p.threadExecutionWidth==32 && p.maxTotalThreadsPerThreadgroup>=128,
                    "Qwen pipeline unavailable or wrong SIMD width");
            return p;
        };
        embed=load(matrixKernel(@"embed")); rms=load(@"rms"); project=load(matrixKernel(@"project"));
        rotate=load(@"rotate_store"); attend=load(@"attend"); swiglu=load(@"swiglu");
        save=load(@"save_layer"); selectID=load(@"select_id");
        auto setup=Clock::now();
        gather=load(matrixKernel(@"replay_embed"),true); irRms=load(@"rms",true); irMat=load(matrixKernel(@"project"),true);
        if constexpr (blocks::mixed) {
            alternate=load(otherProjection());
            irAlternate=load(otherProjection(),true);
        }
        irRotate=load(@"replay_rotate",true); irAttend=load(@"replay_attend",true);
        irSwiglu=load(@"swiglu",true); advance=load(@"advance",true);
        irSelect=load(@"select_id",true); recordID=load(@"record_id",true);
        if (gate!=Gate::Generic)
            irGate=load(gate==Gate::Fused ? @"replay_gate_fused" : @"replay_gate_fixed",true);
        if (projections.qkv==Dot::Pair || projections.vocab==Dot::Pair)
            irPair=load(@"replay_project_pair",true);
        recordStep();
        if (blocks::mixed) {
            fprintf(stderr,"%s=%u device=%s direct=9 indirect=10 stride=%zu bytes=%zu sha256=%s\n",
                    blocks::sensitivity ? "E32 engine layers" : blocks::layered ? "E31 engine layers" : "E30 engine mask",blocks::layered ? L : blocks::mask,
                    gpu.name.UTF8String,compiled::embedStride,compiled::bytes,compiled::sha);
            return;
        }
        if (packed) {
            fprintf(stderr,"E29 engine bits=%u device=%s direct=8 indirect=9 stride=%zu bytes=%zu sha256=%s\n",
                    compiled::bits,gpu.name.UTF8String,compiled::embedStride,compiled::bytes,compiled::sha);
            return;
        }
        fprintf(stderr,"E22 indirect_archive_hits=%u trunk=%u whole=%u gate=%s qkv=%s vocab=%s setup_ms=%.3f\n",
                9u+unsigned(gate!=Gate::Generic)+unsigned(irPair!=nil),replay.prefixCommands,replay.commands(),
                gateName(gate),dotName(projections.qkv),dotName(projections.vocab),
                std::chrono::duration<double,std::milli>(Clock::now()-setup).count());
        fprintf(stderr,"E20 gpu=%s strict_archive_hits=8 SIMD=32 weights=%zu KV=%lu BF16/FP32 sha256=%s\n",
                gpu.name.UTF8String,compiled::bytes,(unsigned long)cache.length,compiled::sha);
    }

    // One command for up to eight prompt IDs, then one command per selected ID.
    // Serial encoding keeps the layer dependencies and causal KV writes ordered.
    unsigned batch(const unsigned* ids,unsigned n,unsigned start,bool head,bool capture,Stats& stats) {
        require(n && n<=8 && start<=C-n && (!capture || (head && n==1)),"invalid batch");
        @autoreleasepool {
            auto cmd=[queue commandBuffer];
            auto e=[cmd computeCommandEncoder];
            require(e!=nil,"no encoder");
            for (unsigned t=0;t<n;++t) encode(e,ids[t],start+t,head && t+1==n,capture);
            [e endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status!=MTLCommandBufferStatusCompleted) {
                NSLog(@"%@",cmd.error);
                throw std::runtime_error("Qwen GPU command failed");
            }
            ++stats.submissions;
            ++stats.waits;
            stats.steps+=n;
            stats.gpuMs+=(cmd.GPUEndTime-cmd.GPUStartTime)*1000;
        }
        if (!head) return 0;
        unsigned next=*static_cast<const unsigned*>(chosen.contents);
        require(next<151669,"GPU selected invalid token");
        return next;
    }
    const float* layer(unsigned l) const { return static_cast<const float*>(trace.contents)+l*D; }
    const float* output() const { return static_cast<const float*>(logits.contents); }

    // A synchronized replay is a benchmark control only. The default
    // encodes all bounded slots before the first (and only) commit.
    Stats autonomous(const Tokens& prompt,unsigned limit,bool sync=false,bool capture=false) {
        admit(prompt,limit);
        Stats s;
        auto start=Clock::now();
        auto elapsed=[&]{return std::chrono::duration<double,std::milli>(Clock::now()-start).count();};
        if (capture && replay.capture.length==sizeof(float)) recordStep(true);
        replay.reset(prompt,limit,capture);
        if (sync) {
            for (unsigned i=0;i<limit;++i) {
                execute(i ? 0 : unsigned(prompt.size()-1),i,1,s);
                require(replay.state().count==i+1,"unexpected step result");
                if (!i) s.firstMs=elapsed();
                if (replay.state().reason) break;
            }
        } else {
            execute(unsigned(prompt.size()-1),0,limit,s);
        }
        replay.validate(prompt,limit);
        auto& t=replay.state();
        s.steps=t.pos;
        s.output.assign(t.ids+t.prefix,t.ids+t.prefix+t.count);
        s.totalMs=elapsed();
        if (!sync) s.firstMs=s.totalMs;
        return s;
    }

    const float* captured(unsigned i) const {
        require(i<64 && replay.capture.length==64*V*sizeof(float),"capture index");
        return static_cast<const float*>(replay.capture.contents)+i*V;
    }

    // Execute only the token-commit command, with a synthetic head decision.
    // The remaining 63 indirect calls must all read zero-length ranges.
    void testImmediateEOS(unsigned token) {
        require(eos(token),"expected terminal ID");
        Tokens prompt{17};
        replay.reset(prompt,64,false);
        static_cast<Tape*>(replay.tape.contents)->pos=1;
        auto list=static_cast<MTLIndirectCommandBufferExecutionRange*>(replay.ranges.contents);
        list[0]=MTLIndirectCommandBufferExecutionRangeMake(replay.commands()-1,1);
        *static_cast<unsigned*>(chosen.contents)=token;
        Stats stats;
        execute(0,0,64,stats);
        require(replay.state().count==1 && replay.state().pos==1 && replay.state().reason==1 &&
                replay.state().ids[1]==token && !list[1].length,"immediate EOS did not cancel playback");
    }

    Stats generate(const Tokens& prompt,unsigned limit) {
        admit(prompt,limit);
        Stats s;
        auto start=Clock::now();
        auto elapsed=[&]{return std::chrono::duration<double,std::milli>(Clock::now()-start).count();};
        unsigned next=0,pos=0;
        while (pos<prompt.size()) {
            unsigned n=std::min(8u,unsigned(prompt.size())-pos);
            next=batch(prompt.data()+pos,n,pos,pos+n==prompt.size(),false,s);
            pos+=n;
        }
        s.firstMs=elapsed();
        s.output.push_back(next);
        while (!eos(next) && s.output.size()<limit) {
            next=batch(&next,1,pos++,true,false,s);
            s.output.push_back(next);
        }
        s.totalMs=elapsed();
        return s;
    }
};
}

#endif
