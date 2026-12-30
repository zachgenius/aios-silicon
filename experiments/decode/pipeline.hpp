#pragma once
#include "engine.hpp"

namespace engine {
inline id<MTLLibrary> compileSource(id<MTLDevice> gpu) {
    NSError *err=nil;
    auto src=[NSString stringWithContentsOfFile:@"experiments/decode/decode.metal"
                     encoding:NSUTF8StringEncoding error:&err];
    require(src!=nil,"missing decode shader");
    auto opts=[MTLCompileOptions new];
    opts.mathMode=MTLMathModeSafe;
    auto lib=[gpu newLibraryWithSource:src options:opts error:&err];
    if (!lib) { NSLog(@"%@",err); throw std::runtime_error("shader compilation failed"); }
    return lib;
}

inline MTLComputePipelineDescriptor* descriptor(id<MTLLibrary> lib,NSString *name) {
    auto desc=[MTLComputePipelineDescriptor new];
    desc.computeFunction=[lib newFunctionWithName:name];
    require(desc.computeFunction!=nil,"missing decode kernel");
    return desc;
}

inline void exportPipeline(id<MTLDevice> gpu, NSURL *url) {
    NSError *err=nil;
    auto lib=compileSource(gpu);
    auto arc=[gpu newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&err];
    if (!arc || ![arc addComputePipelineFunctionsWithDescriptor:descriptor(lib,@"decode") error:&err] ||
        ![arc addComputePipelineFunctionsWithDescriptor:descriptor(lib,@"fork_two") error:&err] ||
        ![arc addComputePipelineFunctionsWithDescriptor:descriptor(lib,@"search_route") error:&err] ||
        ![arc serializeToURL:url error:&err]) {
        NSLog(@"%@",err);
        throw std::runtime_error("Metal archive generation failed");
    }
    printf("E12 archived decode, fork_two and search_route for %s\n",gpu.name.UTF8String);
}

inline id<MTLComputePipelineState> pipeline(id<MTLDevice> gpu, NSString *image,NSString *name=@"decode") {
    NSError *err=nil;
    MTLComputePipelineDescriptor *desc=nil;
    MTLPipelineOption options=MTLPipelineOptionNone;
    if (image) {
        auto path=[image stringByAppendingPathComponent:@"decode.metallib"];
        auto lib=[gpu newLibraryWithURL:[NSURL fileURLWithPath:path] error:&err];
        if (!lib) { NSLog(@"%@",err); throw std::runtime_error("cannot load decoder library"); }
        desc=descriptor(lib,name);
        auto config=[MTLBinaryArchiveDescriptor new];
        config.url=[NSURL fileURLWithPath:[image stringByAppendingPathComponent:@"decode.archive"]];
        auto arc=[gpu newBinaryArchiveWithDescriptor:config error:&err];
        if (!arc) { NSLog(@"%@",err); throw std::runtime_error("cannot load decoder archive"); }
        desc.binaryArchives=@[arc];
        options=MTLPipelineOptionFailOnBinaryArchiveMiss;
    } else {
        desc=descriptor(compileSource(gpu),name);
    }
    auto pipe=[gpu newComputePipelineStateWithDescriptor:desc options:options reflection:nil error:&err];
    if (!pipe) { NSLog(@"%@",err); throw std::runtime_error("pipeline creation failed"); }
    if (image) fprintf(stderr,"E12 strict archive hit for %s on %s\n",name.UTF8String,gpu.name.UTF8String);
    return pipe;
}
}
