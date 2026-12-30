#pragma once
// Uses the same source-free archive workflow as the Qwen kernels.
namespace qgpu {
inline id<MTLLibrary> sourceVM(id<MTLDevice> gpu,const std::string& root) {
    NSError* err=nil;
    auto src=[NSString stringWithContentsOfFile:artifact(root,"runtime.metal").path
                                        encoding:NSUTF8StringEncoding error:&err];
    require(src!=nil,"missing interpreter source");
    auto opts=[MTLCompileOptions new];
    opts.mathMode=MTLMathModeSafe;
    auto lib=[gpu newLibraryWithSource:src options:opts error:&err];
    if (!lib) NSLog(@"%@",err);
    require(lib!=nil,"VM source compilation failed");
    return lib;
}

inline MTLComputePipelineDescriptor* vmDescriptor(id<MTLLibrary> lib,bool score=false) {
    auto fn=[lib newFunctionWithName:(score?@"score4":@"interpret_ranges")];
    require(fn!=nil,"missing interpreter kernel");
    auto desc=[MTLComputePipelineDescriptor new];
    desc.computeFunction=fn;
    desc.supportIndirectCommandBuffers=score;
    return desc;
}

inline void exportVM(const std::string& root="build/vm",bool withScore=false) {
    auto gpu=MTLCreateSystemDefaultDevice();
    require(gpu!=nil,"no Metal GPU");
    NSError* err=nil;
    auto lib=sourceVM(gpu,root);
    auto desc=vmDescriptor(lib);
    auto arc=[gpu newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&err];
    require(arc && [arc addComputePipelineFunctionsWithDescriptor:desc error:&err],"cannot archive VM");
    if (withScore) {
        auto head=vmDescriptor(lib,true);
        require([arc addComputePipelineFunctionsWithDescriptor:head error:&err],"cannot archive score head");
    }
    require([arc serializeToURL:artifact(root,"vm.archive") error:&err],"cannot save VM archive");
    printf("E50 export device=%s kernel=interpret_ranges\n",gpu.name.UTF8String);
}

inline id<MTLComputePipelineState> interpreterPipeline(id<MTLDevice> gpu,bool native,
                                                        const std::string& root="build/vm",bool score=false) {
    NSError* err=nil;
    auto lib=native?[gpu newLibraryWithURL:artifact(root,"vm.metallib") error:&err]:sourceVM(gpu,root);
    require(lib!=nil,"missing VM library");
    auto desc=vmDescriptor(lib,score);
    if (native) {
        auto cfg=[MTLBinaryArchiveDescriptor new];
        cfg.url=artifact(root,"vm.archive");
        auto arc=[gpu newBinaryArchiveWithDescriptor:cfg error:&err];
        require(arc!=nil,"cannot load VM archive");
        desc.binaryArchives=@[arc];
    }
    auto pipe=[gpu newComputePipelineStateWithDescriptor:desc
                options:(native?MTLPipelineOptionFailOnBinaryArchiveMiss:MTLPipelineOptionNone)
                reflection:nil error:&err];
    if (!pipe) NSLog(@"%@",err);
    require(pipe!=nil,native?"strict VM pipeline unavailable":"VM pipeline unavailable");
    if (native) fprintf(stderr,"E50 strict_archive_hits=1 kernel=%s\n",score?"score4":"interpret_ranges");
    return pipe;
}
}
