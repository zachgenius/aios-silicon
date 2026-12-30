#pragma once
// Included after the qgpu engine types. A reusable dispatch list covers
// one transformer position. Its shorter prefix omits the vocabulary head.
namespace qgpu {
struct Tape {
    unsigned pos,prefix,limit,count,reason,capture,ids[C];
};
static_assert(sizeof(Tape)==134*4 && sizeof(MTLIndirectCommandBufferExecutionRange)==8);

struct Replay {
    using Buffer=id<MTLBuffer>;
    using Pipe=id<MTLComputePipelineState>;
    using Op=id<MTLIndirectComputeCommand>;
    static constexpr unsigned trunk=1+L*9+1, whole=trunk+5;
    id<MTLIndirectCommandBuffer> program;
    Buffer tape,ranges,constants,capture;
    unsigned cursor=0;
    unsigned prefixCommands=0,scoreCommands=0,capacity=0,outputs=0;
    unsigned commands() const { return capacity; }

    // Legacy recorder only. Compiled programs supply their own geometry.
    void allocate(id<MTLDevice> gpu,bool debug,bool fused) {
        allocatePlan(gpu,debug,trunk-(fused ? L : 0),whole-(fused ? L : 0),64);
    }

    void allocatePlan(id<MTLDevice> gpu,bool debug,unsigned prefix,unsigned count,unsigned limit) {
        require(prefix>0 && prefix<count && limit>0 && limit<=64,"invalid replay dimensions");
        prefixCommands=prefix;
        scoreCommands=0;
        capacity=count;
        outputs=limit;
        auto desc=[MTLIndirectCommandBufferDescriptor new];
        desc.commandTypes=MTLIndirectCommandTypeConcurrentDispatch;
        desc.inheritPipelineState=NO;
        desc.inheritBuffers=NO;
        desc.maxKernelBufferBindCount=6;
        program=[gpu newIndirectCommandBufferWithDescriptor:desc maxCommandCount:commands() options:0];
        tape=[gpu newBufferWithLength:sizeof(Tape) options:MTLResourceStorageModeShared];
        ranges=[gpu newBufferWithLength:outputs*sizeof(MTLIndirectCommandBufferExecutionRange) options:MTLResourceStorageModeShared];
        constants=[gpu newBufferWithLength:capacity*256 options:MTLResourceStorageModeShared];
        capture=[gpu newBufferWithLength:(debug ? outputs*V : 1)*sizeof(float) options:MTLResourceStorageModeShared];
        require(program && tape && ranges && constants && capture,"cannot allocate indirect Qwen step");
        cursor=0;
    }

    struct Binding {
        Buffer buffer;
        size_t offset=0;
    };
    void record(Pipe p,unsigned groups,unsigned size,std::initializer_list<Binding> buffers,
                unsigned a=0,unsigned b=0) {
        require(cursor<commands() && p.supportIndirectCommandBuffers,"invalid ICB step");
        Op cmd=[program indirectComputeCommandAtIndex:cursor];
        [cmd setComputePipelineState:p];
        unsigned index=0;
        for (auto& x:buffers) {
            if (x.buffer) [cmd setKernelBuffer:x.buffer offset:x.offset atIndex:index];
            ++index;
        }
        if (a || b) {
            auto pair=static_cast<unsigned*>(constants.contents)+cursor*64;
            pair[0]=a;
            pair[1]=b;
            [cmd setKernelBuffer:constants offset:cursor*256 atIndex:5];
        }
        [cmd setBarrier];
        [cmd concurrentDispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(size,1,1)];
        ++cursor;
    }

    void reset(const Tokens& prompt,unsigned limit,bool debug) {
        require(limit && limit<=outputs && (!debug || capture.length==outputs*V*sizeof(float)),
                "replay limit or capture");
        Tape t{};
        t.prefix=unsigned(prompt.size());
        t.limit=limit;
        t.capture=debug;
        std::fill_n(t.ids,C,UINT32_MAX);
        std::copy(prompt.begin(),prompt.end(),t.ids);
        std::memcpy(tape.contents,&t,sizeof(t));
        auto list=static_cast<MTLIndirectCommandBufferExecutionRange*>(ranges.contents);
        std::fill_n(list,outputs,MTLIndirectCommandBufferExecutionRangeMake(0,0));
        list[0]=MTLIndirectCommandBufferExecutionRangeMake(0,commands());
        if (debug) std::fill_n(static_cast<float*>(capture.contents),outputs*V,NAN);
    }
    const Tape& state() const { return *static_cast<const Tape*>(tape.contents); }
    void validate(const Tokens& prompt,unsigned limit) const {
        auto& t=state();
        require(t.limit==limit && t.prefix==prompt.size() && t.count && t.count<=limit &&
                t.pos==t.prefix+t.count-1 && t.pos<C,"GPU work or count mismatch");
        require(std::equal(prompt.begin(),prompt.end(),t.ids),"prompt overwritten");
        require(t.reason==(eos(t.ids[t.pos]) ? 1u : 2u) && (t.reason==1 || t.count==limit),
                "incorrect termination");
        for (unsigned i=t.prefix;i<=t.pos;++i)
            require(t.ids[i]<151669 && (i==t.pos || !eos(t.ids[i])),"invalid GPU output");
        for (unsigned i=t.pos+1;i<C;++i) require(t.ids[i]==UINT32_MAX,"write beyond stop");
        auto list=static_cast<const MTLIndirectCommandBufferExecutionRange*>(ranges.contents);
        for (unsigned i=0;i<outputs;++i)
            require(!list[i].location && list[i].length==(i<t.count ? commands() : 0u),"bad execution range");
    }
};
}
