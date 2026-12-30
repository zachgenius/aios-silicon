#pragma once
// E28. Each microbenchmark reuses the serving program's projection recorder.
namespace qgpu {
struct ProjectionProbe : SweepProbe {
    ProjectionProbe(Metal& engine,Dot dot,bool head,const qref::CPU::ProjectionCapture& cpu)
        :SweepProbe(engine,head ? cpu.headInput.data() : cpu.input.data(),head ? D : L*D,
                    head ? V : L*4096) {
        if (head) {
            m.recordProjection(r,dot,0,V,{inputs},{outputs});
        } else for (unsigned l=0;l<L;++l) {
            size_t b=compiled::layers+l*compiled::stride;
            m.recordProjection(r,dot,b+compiled::qkv,4096,
                               {inputs,l*D*sizeof(float)},{outputs,l*4096*sizeof(float)});
        }
        require(r.cursor==(head ? 1u : L),"projection sweep work drift");
    }
    const float* values() const { return static_cast<const float*>(outputs.contents); }
};

struct ProjectionSeries {
    const char* name;
    ProjectionProbe probes[3];
    std::vector<float> reference;

    ProjectionSeries(Metal& engine,bool head,const qref::CPU::ProjectionCapture& cpu,
                     const std::vector<float>& logits)
        :name(head ? "vocab" : "qkv"),
         probes{{engine,Dot::Generic,head,cpu},{engine,Dot::Fixed,head,cpu},{engine,Dot::Pair,head,cpu}},
         reference(head ? V : L*4096) {
        for (unsigned p=0;p<3;++p) {
            auto& probe=probes[p];
            probe.measure();
            auto out=probe.values();
            if (!p) std::copy_n(out,reference.size(),reference.data());
            require(std::equal(reference.begin(),reference.end(),out),"projection mismatch");
            double error=0;
            if (head) error=relative(logits.data(),out,V);
            else for (unsigned l=0;l<L;++l) {
                for (unsigned offset:{0u,2048u,3072u}) {
                    unsigned i=l*4096+offset;
                    error=std::max(error,relative(cpu.qkv.data()+i,out+i,offset ? 1024 : 2048));
                }
            }
            printf("proj_check,%s,%u,%u,%zu,%.9g\n",name,p,probe.r.cursor,reference.size(),error);
        }
    }

    void triple(unsigned round) {
        for (unsigned slot=0;slot<3;++slot) {
            unsigned p=kernelOrders[round%6][slot];
            auto& probe=probes[p];
            double ms=probe.measure();
            require(std::equal(reference.begin(),reference.end(),probe.values()),"timed projection drift");
            printf("proj,%s,%u,%u,%u,%u,%.9f\n",name,round,slot,p,probe.sweeps,ms);
        }
    }
};

static void projectionSweeps(const std::string& image,qref::CPU& cpu,const Tokens& prompt) {
    // One weight allocation and queue for all six isolated programs.
    Metal engine(image,Gate::Fixed,{Dot::Pair,Dot::Generic});
    auto capture=std::make_unique<qref::CPU::ProjectionCapture>();
    std::vector<float> logits;
    cpu.reset();
    for (size_t i=0;i<prompt.size();++i)
        logits=cpu.step(prompt[i],nullptr,i+1==prompt.size() ? capture.get() : nullptr);
    ProjectionSeries qkv(engine,false,*capture,logits),head(engine,true,*capture,logits);
    ProjectionSeries* series[]={&qkv,&head};
    puts("proj,site,round,slot,mode,sweeps,ms_per_sweep");
    for (unsigned i=0;i<36;++i) {
        require(NSProcessInfo.processInfo.thermalState!=NSProcessInfoThermalStateCritical,"critical thermal state");
        series[i%2]->triple(i);
        series[1-i%2]->triple(i);
    }
    puts("E28 PASS 216 isolated trials");
    fflush(stdout);
}
}

static void projectionTest(const std::string& image,const Tokenizer& tok,bool calibrate) {
    verified(original,1503300328,compiled::original);
    @autoreleasepool {
        qref::CPU cpu(original);
        projectionSweeps(image,cpu,tok.encode(raw,false));
    }
    if (calibrate) {
        puts("E28 calibration complete");
        return;
    }
    // Choices frozen at 0625fff. Each experiment has its own tape, KV and weights.
    Metal engines[]={Metal(image,Gate::Fixed),
                     Metal(image,Gate::Fixed,{Dot::Pair,Dot::Generic}),
                     Metal(image,Gate::Fixed,{Dot::Generic,Dot::Pair})};
    matchedRequests(engines,tok,"proj");
    puts("E28 PASS 72 matched request trials");
}
