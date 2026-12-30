#pragma once
struct Job {
    Task task;
    unsigned flags,cap,used,leaves,pruned,answer,path[62];
};
static_assert(sizeof(Job)==74*4);

struct BudgetRunner {
    id<MTLDevice> gpu;
    id<MTLCommandQueue> queue;
    id<MTLBuffer> buffer;
    id<MTLComputePipelineState> pipe;

    BudgetRunner() {
        gpu=MTLCreateSystemDefaultDevice();
        queue=[gpu newCommandQueue];
        NSError* err=nil;
        auto src=[NSString stringWithContentsOfFile:@"experiments/qwen/reserve.metal"
                                          encoding:NSUTF8StringEncoding error:&err];
        require(src && queue,"missing budget kernel or device");
        auto lib=[gpu newLibraryWithSource:src options:nil error:&err];
        if (!lib) NSLog(@"%@",err);
        auto fn=[lib newFunctionWithName:@"reserve_search"];
        require(fn!=nil,"missing reserve_search");
        pipe=[gpu newComputePipelineStateWithFunction:fn error:&err];
        require(pipe!=nil,"budget pipeline");
        buffer=[gpu newBufferWithLength:sizeof(Job) options:MTLResourceStorageModeShared];
        require(buffer!=nil,"no job memory");
    }
    Job solve(const Task& task,unsigned cap,unsigned flags) {
        require(cap && cap<=62 && flags<4,"bad budget");
        Job job{};
        job.task=task;
        job.flags=flags;
        job.cap=cap;
        std::memcpy(buffer.contents,&job,sizeof(job));
        auto cmd=[queue commandBuffer];
        auto e=[cmd computeCommandEncoder];
        require(e!=nil,"budget encoder");
        [e setComputePipelineState:pipe];
        [e setBuffer:buffer offset:0 atIndex:0];
        [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)];
        [e endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        require(cmd.status==MTLCommandBufferStatusCompleted,"budget command failed");
        auto& r=*static_cast<const Job*>(buffer.contents);
        require(r.used<=cap,"budget failure");
        for (unsigned k=r.used;k<62;++k) require(!r.path[k],"budget tail");
        return r;
    }
};

inline void budgetStudy() {
    BudgetRunner runner;
    auto cases=tasks("experiments/qwen/reserve.txt");
    printf("budget,%s,%zu\n",runner.gpu.name.UTF8String,cases.size());
    for (unsigned i=0;i<cases.size();++i) for (unsigned cap:{5u,9u,16u,62u})
        for (unsigned flags=0;flags<4;++flags) @autoreleasepool {
            auto r=runner.solve(cases[i],cap,flags);
            require(r.used && (cap!=62 || r.answer),"missed full budget");
            printf("job,%u,%u,%u,%u,%u,%u,%u",i,cap,flags,r.used,r.leaves,r.pruned,r.answer);
            for (unsigned k=0;k<r.used;++k) printf(",%u",r.path[k]);
            puts("");
        }
    puts("reason PASS");
}
