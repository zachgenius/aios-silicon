// E25. The M3 Max samples compute encoders, so bracket the same ICB at
// two granularities and retain untouched single-encoder command controls.
#include "metal.hpp"
#include "tokenizer.hpp"
#include <array>

namespace qgpu {
struct OperatorProbe {
    static_assert(Replay::whole==259 && Replay::trunk==254);
    Metal& m;
    id<MTLCounterSampleBuffer> counter;
    double nsPerTick;

    explicit OperatorProbe(Metal& engine):m(engine) {
        require([m.gpu supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary],
                "no stage timestamps on this GPU");
        auto desc=[MTLCounterSampleBufferDescriptor new];
        for (id<MTLCounterSet> set in m.gpu.counterSets)
            if ([set.name isEqual:MTLCommonCounterSetTimestamp]) desc.counterSet=set;
        require(desc.counterSet!=nil,"no timestamp counter");
        desc.storageMode=MTLStorageModeShared;
        desc.sampleCount=2*Replay::whole;
        NSError* error=nil;
        counter=[m.gpu newCounterSampleBufferWithDescriptor:desc error:&error];
        require(counter!=nil,"cannot create timestamp buffer");
        MTLTimestamp cpu,a,b;
        [m.gpu sampleTimestamps:&cpu gpuTimestamp:&a];
        auto t=Clock::now();
        [NSThread sleepForTimeInterval:.1];
        [m.gpu sampleTimestamps:&cpu gpuTimestamp:&b];
        require(b>a,"invalid GPU clock");
        nsPerTick=std::chrono::duration<double,std::nano>(Clock::now()-t).count()/(b-a);
        printf("E25 gpu_ns_per_tick=%.9f\n",nsPerTick);
    }

    // Coarse boundaries isolate the large tied output projection from the trunk.
    // Fine indices match the 9 dispatches per layer in Metal::recordStep.
    static constexpr unsigned ends[]={254,255,256,259};
    static constexpr unsigned group(unsigned i) {
        if (!i) return 0;
        if (i<253) return 1+(i-1)%9;
        if (i<256) return i-243;
        return i<258 ? 13 : 14;
    }

    void step(const Tokens& prompt,unsigned expected,const std::vector<float>& logits,
              unsigned mode,int round) {
        @autoreleasepool {
            auto& replay=m.replay;
            replay.reset(prompt,1,false);
            static_cast<Tape*>(replay.tape.contents)->pos=unsigned(prompt.size()-1);
            // A stale head or selection from the direct control must never pass.
            std::fill_n(static_cast<float*>(m.logits.contents),V,NAN);
            *static_cast<unsigned*>(m.chosen.contents)=UINT32_MAX;
            Stats stats;
            std::array<double,19> us{};
            double span=0;
            if (!mode) {
                m.execute(0,0,1,stats);
            } else {
                auto cmd=[m.queue commandBuffer];
                unsigned n=mode==1 ? std::size(ends) : Replay::whole;
                unsigned first=0;
                for (unsigned i=0;i<n;++i) {
                    unsigned end=mode==1 ? ends[i] : i+1;
                    auto pass=[MTLComputePassDescriptor computePassDescriptor];
                    auto a=pass.sampleBufferAttachments[0];
                    a.sampleBuffer=counter;
                    a.startOfEncoderSampleIndex=i*2;
                    a.endOfEncoderSampleIndex=i*2+1;
                    auto e=[cmd computeCommandEncoderWithDescriptor:pass];
                    m.bindReplay(e);
                    [e executeCommandsInBuffer:replay.program withRange:NSMakeRange(first,end-first)];
                    [e endEncoding];
                    first=end;
                }
                [cmd commit];
                [cmd waitUntilCompleted];
                require(cmd.status==MTLCommandBufferStatusCompleted,"sampled command failed");
                stats.gpuMs=1000*(cmd.GPUEndTime-cmd.GPUStartTime);
                auto data=[counter resolveCounterRange:NSMakeRange(0,2*n)];
                require(data.length==2*n*sizeof(MTLCounterResultTimestamp),"incomplete counter data");
                auto stamps=static_cast<const MTLCounterResultTimestamp*>(data.bytes);
                for (unsigned i=0;i<n;++i) {
                    auto a=stamps[2*i].timestamp,b=stamps[2*i+1].timestamp;
                    require(a && b>=a && b!=MTLCounterErrorValue,"invalid timestamps");
                    us[mode==1 ? i : 4+group(i)]+=(b-a)*nsPerTick/1000;
                }
                span=(stamps[2*n-1].timestamp-stamps[0].timestamp)*nsPerTick/1000;
                require(span>0 && span<=stats.gpuMs*1050,"counter clock outside command");
            }
            replay.validate(prompt,1);
            require(replay.state().ids[prompt.size()]==expected &&
                    std::equal(logits.begin(),logits.end(),m.output()),"sampled logits or ID changed");
            if (round<0) return;
            printf("step,%zu,%d,%u,%u,%.6f,%.6f",prompt.size(),round,mode,expected,stats.gpuMs*1000,span);
            for (double t:us) printf(",%.6f",t);
            puts("");
        }
    }

    void run(Tokens input) {
        auto ids=m.generate(input,64).output;
        require(input.size()==5 && ids.size()==64,"wrong trajectory");
        input.insert(input.end(),ids.begin(),ids.end());
        puts("step,context,round,mode,id,command_us,span_us,trunk,final_norm,head,choice,embed,rms1,qkv,rotate,attention,out,rms2,gate_up,swiglu,down,advance,norm,vocab,select,record");
        for (unsigned n:{5u,64u}) {
            Tokens prompt(input.begin(),input.begin()+n);
            // Leave positions [0,n-2] in KV. Each replay overwrites position n-1.
            require(m.generate(prompt,1).output==Tokens{input[n]},"prefix drift");
            std::vector<float> logits(m.output(),m.output()+V);
            for (unsigned mode=0;mode<3;++mode) step(prompt,input[n],logits,mode,-1);
            std::array<unsigned,3> order{0,1,2};
            for (int r=0;r<18;++r) {
                for (auto mode:order) step(prompt,input[n],logits,mode,r);
                std::next_permutation(order.begin(),order.end());
            }
        }
        puts("E25 verified=108 full_logits=151936");
    }
};
}

int main() {
    @autoreleasepool {
        try {
            const std::string path="build/qwen/tokenizer.json";
            qgpu::verified(path,11422654,compiled::tokens);
            qtext::Tokenizer tok(path);
            // E25 groups dispatch indices from the original nine-command layer.
            qgpu::Metal engine("build/qwen",qgpu::Gate::Generic);
            qgpu::OperatorProbe(engine).run(tok.encode("The capital of France is",false));
        } catch (const std::exception& e) { fprintf(stderr,"%s\n",e.what()); return 1; }
    }
}
