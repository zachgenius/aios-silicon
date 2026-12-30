// One fixed GPU step. Each indirect command stores its own bindings.
// The position changes on device, even between replays in the same group.
struct Replay {
    bool enabled=getenv("AIOS_Q4_ICB") && string(getenv("AIOS_Q4_ICB"))=="1";
    bool recording=false;
    static constexpr unsigned capacity=1400;
    id<MTLIndirectCommandBuffer> program=nil;
    Buf constants,params,key,value,capture,metadata;
    vector<id<MTLResource>> reads,writes;
    unsigned count=0;

    template<class Engine>
    void build(Engine& m) {
        need(m.group && m.kernels==5 && m.batch==1 && !m.pos,"replay configuration");
        auto start=Clock::now();
        auto desc=[MTLIndirectCommandBufferDescriptor new];
        desc.commandTypes=MTLIndirectCommandTypeConcurrentDispatch;
        desc.inheritPipelineState=NO;
        desc.inheritBuffers=NO;
        desc.maxKernelBufferBindCount=15;
        program=[m.gpu newIndirectCommandBufferWithDescriptor:desc maxCommandCount:capacity options:0];
        need(program!=nil,"indirect allocation");
        constants=m.alloc(capacity*64);
        params=m.alloc(3*64);
        key=m.alloc(512);
        value=m.alloc(512);
        capture=m.alloc(m.group*V);
        metadata=m.alloc(sizeof(m.meta)/4);
        memcpy(metadata.ptr(),m.meta,sizeof(m.meta));
        reads={constants.b,metadata.b,m.word.b};
        for(auto b:m.chunks) reads.push_back(b.b);
        for(auto& item:m.weights) reads.push_back(item.second.b);
        recording=true;
        m.feedback();
        m.layers();
        m.head(0);
        m.selectToken();
        recording=false;
        fprintf(stderr,"E63 recorded %u commands, %zu read, %zu mutable, build %.3f ms\n",
                count,reads.size(),writes.size(),ms(start,Clock::now()));
    }
    void record(const char* name,id<MTLComputePipelineState> pipe,unsigned threads,
                initializer_list<Buf> args,Config p) {
        unsigned width=min(threads,128u);
        need(count<capacity && pipe.supportIndirectCommandBuffers && threads%width==0,"indirect shape");
        auto op=[program indirectComputeCommandAtIndex:count];
        [op setComputePipelineState:pipe];
        auto bind=[&](Buf b,unsigned index) {
            need(b.off<b.b.length,"indirect offset");
            [op setKernelBuffer:b.b offset:b.off atIndex:index];
            if(find(reads.begin(),reads.end(),b.b)==reads.end() &&
               find(writes.begin(),writes.end(),b.b)==writes.end()) writes.push_back(b.b);
        };
        unsigned index=0;
        for(auto b:args) bind(b,index++);
        if(!strcmp(name,"rotate_qk")) bind(params.at(p.x==512?64:128),12);
        else if(!strcmp(name,"ple_add") || !strcmp(name,"attend") || !strcmp(name,"cache_one"))
            bind(params,12);
        else if(p.x) {
            auto b=constants.at(count*64);
            memcpy(b.ptr(),&p,sizeof(p));
            bind(b,12);
        }
        [op setBarrier];
        [op concurrentDispatchThreadgroups:MTLSizeMake(threads/width,1,1)
                    threadsPerThreadgroup:MTLSizeMake(width,1,1)];
        ++count;
    }
    void declare(id<MTLComputeCommandEncoder> enc) {
        [enc useResources:reads.data() count:reads.size() usage:MTLResourceUsageRead];
        [enc useResources:writes.data() count:writes.size() usage:MTLResourceUsageRead|MTLResourceUsageWrite];
    }
};
