#pragma once
// E27. Included after the E22 oracle and boundary controls in main.mm.
namespace qgpu {
constexpr unsigned kernelOrders[][3]={{0,1,2},{2,1,0},{1,2,0},{0,2,1},{2,0,1},{1,0,2}};

// Timed ICB replay shared by the E27 and E28 isolated probes.
struct SweepProbe {
    static constexpr unsigned sweeps=4;
    Metal& m;
    Replay r;
    id<MTLBuffer> inputs,outputs;

    SweepProbe(Metal& engine,const float* data,size_t count,size_t size):m(engine) {
        inputs=[m.gpu newBufferWithBytes:data length:count*sizeof(float)
                               options:MTLResourceStorageModeShared];
        outputs=[m.gpu newBufferWithLength:size*sizeof(float) options:MTLResourceStorageModeShared];
        require(inputs && outputs,"sweep allocation");
        r.allocate(m.gpu,false,m.gate==Gate::Fused);
    }
    double measure() {
        @autoreleasepool {
            std::fill_n(static_cast<float*>(outputs.contents),outputs.length/sizeof(float),NAN);
            auto cmd=[m.queue commandBuffer];
            auto e=[cmd computeCommandEncoder];
            require(e!=nil,"sweep encoder");
            [e useResource:m.weights usage:MTLResourceUsageRead];
            [e useResource:r.constants usage:MTLResourceUsageRead];
            [e useResource:inputs usage:MTLResourceUsageRead];
            [e useResource:outputs usage:MTLResourceUsageRead|MTLResourceUsageWrite];
            for (unsigned i=0;i<sweeps;++i)
                [e executeCommandsInBuffer:r.program withRange:NSMakeRange(0,r.cursor)];
            [e endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            require(cmd.status==MTLCommandBufferStatusCompleted && cmd.GPUEndTime>cmd.GPUStartTime,
                    "sweep command failed");
            return 1000*(cmd.GPUEndTime-cmd.GPUStartTime)/sweeps;
        }
    }
};

struct GateProbe : SweepProbe {
    static constexpr unsigned F=3072;
    GateProbe(Metal& engine,const qref::CPU::GateCapture& cpu)
        :SweepProbe(engine,cpu.input.data(),cpu.input.size(),L*2*F) {
        for (unsigned l=0;l<L;++l)
            m.recordGate(r,blocks::binding(l),
                         {inputs,l*D*sizeof(float)},{outputs,l*2*F*sizeof(float)});
        require(r.cursor==(m.gate==Gate::Fused ? L : 2*L),"wrong gate dispatch count");
    }

    const float* layer(unsigned l) const {
        return static_cast<const float*>(outputs.contents)+l*2*F;
    }
};

static void isolated(Metal (&engines)[3],const qref::CPU::GateCapture& cpu) {
    GateProbe probes[]={{engines[0],cpu},{engines[1],cpu},{engines[2],cpu}};
    std::vector<float> reference(L*GateProbe::F);
    for (unsigned p=0;p<3;++p) {
        auto& g=probes[p];
        g.measure();
        double worst=0;
        for (unsigned l=0;l<L;++l) {
            unsigned offset=l*GateProbe::F;
            auto ref=reference.data()+offset;
            if (!p) std::copy_n(g.layer(l),GateProbe::F,ref);
            require(std::equal(ref,ref+GateProbe::F,g.layer(l)),"SwiGLU output drift");
            worst=std::max(worst,relative(cpu.output.data()+offset,g.layer(l),GateProbe::F));
        }
        printf("gate_check,%u,%u,%u,%.9g\n",p,g.r.cursor,L*GateProbe::F,worst);
    }
    puts("gate,round,slot,mode,sweeps,ms_per_sweep");
    for (unsigned i=0;i<36;++i) for (unsigned slot=0;slot<3;++slot) {
        unsigned p=kernelOrders[i%6][slot];
        auto& g=probes[p];
        double ms=g.measure();
        for (unsigned l=0;l<L;++l) {
            auto ref=reference.data()+l*GateProbe::F;
            require(std::equal(ref,ref+GateProbe::F,g.layer(l)),"timed gate drift");
        }
        printf("gate,%u,%u,%u,%u,%.9f\n",i,slot,p,g.sweeps,ms);
    }
    fflush(stdout);
}
}

// E27 and E28 share the identical four workloads, oracle and trial schedule.
// Engines are ordered baseline, first independent change, second independent change.
static void matchedRequests(Metal (&engines)[3],const Tokenizer& tok,const char* tag) {
    const auto a=tok.encode(raw,false),b=tok.encode(chat,true);
    Workload jobs[]={{"short",a,12,{}},{"long",a,64,{}},{"early",b,32,{}},
                     {"pens",tok.encode(pens,true),64,{}}};
    {
        qref::CPU cpu(original);
        for (auto& engine:engines) limits(engine,tok,a,b);
        for (auto& j:jobs) {
            j.expected=audit(j.name,engines[0],cpu,j.prompt,j.cap,true);
            for (unsigned p:{1u,2u}) {
                auto& engine=engines[p];
                auto s=engine.autonomous(j.prompt,j.cap,false,true);
                require(s.output==j.expected && s.steps==j.prompt.size()+j.expected.size()-1 &&
                        s.submissions==1 && s.waits==1,"candidate work drift");
                for (unsigned i=0;i<64;++i) {
                    auto v=engine.captured(i);
                    if (i<s.output.size()) require(std::equal(v,v+V,engines[0].captured(i)),"candidate logit drift");
                    else require(std::all_of(v,v+V,[](float x){return std::isnan(x);}),"capture past stop");
                }
                printf("%s_logits,%s,%u,%zu\n",tag,j.name,p,j.expected.size()*V);
            }
            fflush(stdout);
        }
    }
    auto trial=[&](Workload& j,unsigned p) {
        auto r=engines[p].autonomous(j.prompt,j.cap);
        require(r.output==j.expected && r.steps==j.prompt.size()+j.expected.size()-1 &&
                r.submissions==1 && r.waits==1 && r.gpuMs>0 && r.totalMs>0,"kernel trial drift");
        return r;
    };
    for (auto& j:jobs) for (unsigned p=0;p<3;++p) trial(j,p);
    printf("%s_request,round,index,slot,task,mode,steps,ids,stop,commits,waits,wall_ms,gpu_ms,thermal\n",tag);
    for (unsigned i=0;i<6;++i) for (unsigned k=0;k<4;++k) {
        unsigned j=(i+k)%4;
        for (unsigned slot=0;slot<3;++slot) {
            auto thermal=NSProcessInfo.processInfo.thermalState;
            require(thermal!=NSProcessInfoThermalStateCritical,"critical thermal state");
            unsigned p=kernelOrders[(i+j)%6][slot];
            auto r=trial(jobs[j],p);
            printf("%s_request,%u,%u,%u,%s,%u,%u,%zu,%s,%u,%u,%.6f,%.6f,%ld\n",tag,i,k,slot,
                   jobs[j].name,p,r.steps,r.output.size(),eos(r.output.back())?"eos":"length",
                   r.submissions,r.waits,r.totalMs,r.gpuMs,(long)thermal);
            fflush(stdout);
        }
    }
}

static void gateTest(const std::string& image,const Tokenizer& tok) {
    verified(original,1503300328,compiled::original);
    Metal engines[]={Metal(image,Gate::Generic),Metal(image,Gate::Fixed),Metal(image,Gate::Fused)};
    {
        auto a=tok.encode(raw,false);
        qref::CPU cpu(original);
        qref::CPU::GateCapture capture;
        for (size_t i=0;i<a.size();++i) cpu.step(a[i],i+1==a.size() ? &capture : nullptr);
        isolated(engines,capture);
    }
    matchedRequests(engines,tok,"gate");
    puts("E27 PASS 108 isolated and 72 matched request trials");
}
