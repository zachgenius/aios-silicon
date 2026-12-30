#pragma once
struct Query { Task task; unsigned matches; };
static_assert(sizeof(Query)==28);

inline void exact(std::vector<Query>& jobs) {
    require(!jobs.empty() && jobs.size()<=2048,"invalid exact batch");
    for (auto& q:jobs) {
        require(q.task.target<=495,"bad exact target");
        for (unsigned x:q.task.a) require(x>=1 && x<=99,"bad exact operand");
    }
    auto gpu=MTLCreateSystemDefaultDevice();
    auto queue=[gpu newCommandQueue];
    NSError* err=nil;
    auto src=[NSString stringWithContentsOfFile:@"experiments/qwen/exact.metal"
                                      encoding:NSUTF8StringEncoding error:&err];
    require(src && queue,"missing subset kernel or device");
    auto lib=[gpu newLibraryWithSource:src options:nil error:&err];
    if (!lib) NSLog(@"%@",err);
    auto fn=[lib newFunctionWithName:@"subsets"];
    require(fn!=nil,"missing subset kernel");
    auto pipe=[gpu newComputePipelineStateWithFunction:fn error:&err];
    require(pipe && pipe.threadExecutionWidth==32,"exact search requires SIMD width 32");
    auto bytes=jobs.size()*sizeof(Query);
    auto buffer=[gpu newBufferWithBytes:jobs.data() length:bytes options:MTLResourceStorageModeShared];
    auto cmd=[queue commandBuffer];
    auto e=[cmd computeCommandEncoder];
    require(e && buffer,"exact allocation");
    [e setComputePipelineState:pipe];
    [e setBuffer:buffer offset:0 atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake(jobs.size(),1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [e endEncoding];
    [cmd commit];
    [cmd waitUntilCompleted];
    require(cmd.status==MTLCommandBufferStatusCompleted,"exact dispatch failed");
    std::memcpy(jobs.data(),buffer.contents,bytes);
    fprintf(stderr,"exact device=%s width=32 requests=%zu submissions=1 waits=1\n",
            gpu.name.UTF8String,jobs.size());
}

// Accumulate the masks attaining each sum. Process high sums first so each
// item can be taken at most once, even with duplicated values.
inline unsigned referenceMatches(const Task& t) {
    unsigned sums[496]={1};
    for (int i=0;i<5;++i) {
        for (int j=495;j>=int(t.a[i]);--j)
            sums[j]|=sums[j-t.a[i]]<<(16>>i);
    }
    return sums[t.target];
}

inline void exactStudy() {
    std::vector<Query> jobs;
    for (auto file:{"experiments/qwen/subsets.txt","experiments/qwen/reserve.txt"})
        for (auto t:tasks(file)) jobs.push_back({t,0});
    for (Task t:{Task{{1,2,4,8,16},0},Task{{99,99,99,99,99},0},Task{{1,1,1,1,1},0},
                 Task{{2,3,5,7,12},0}})
        for (;t.target<=495;++t.target) jobs.push_back({t,0});
    auto original=jobs;
    exact(jobs);
    for (size_t i=0;i<jobs.size();++i) {
        auto& t=original[i].task;
        require(!std::memcmp(&t,&jobs[i].task,sizeof(Task)) &&
                jobs[i].matches==referenceMatches(t),"exact mask mismatch");
        printf("exact,%zu,%u,%08x\n",i,t.target,jobs[i].matches);
    }
    puts("E39 PASS");
}
