// Fixed ABI for our local G15S arithmetic probes. Build and replay in separate processes.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include <cstdint>

static NSURL *url(const char *path) {
    return [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
}
static int fail(const char *what,NSError *err=nil){
    fprintf(stderr,"%s %s\n",what,err?err.localizedDescription.UTF8String:"");
    return 1;
}
int main(int argc,char **argv){ @autoreleasepool {
    if(argc!=4)return fail("expected build source archive OR run library archive");
    auto device=MTLCreateSystemDefaultDevice();
    if(![device.name isEqualToString:@"Apple M3 Max"])return fail("requires M3 Max");
    NSError *err=nil;
    bool build=!strcmp(argv[1],"build");
    if(!build && strcmp(argv[1],"run"))return fail("unknown mode");
    id<MTLLibrary> lib=nil;
    auto cfg=[MTLBinaryArchiveDescriptor new];
    if(build){
        auto src=[NSString stringWithContentsOfURL:url(argv[2]) encoding:NSUTF8StringEncoding error:&err];
        if(!src)return fail("source",err);
        auto opt=[MTLCompileOptions new];
        opt.mathMode=MTLMathModeSafe;
        lib=[device newLibraryWithSource:src options:opt error:&err];
    }else{
        cfg.url=url(argv[3]);
        lib=[device newLibraryWithURL:url(argv[2]) error:&err];
    }
    if(!lib)return fail("library",err);
    auto desc=[MTLComputePipelineDescriptor new];
#ifdef AIOS_BUILD_ICB
    desc.supportIndirectCommandBuffers=YES;
#endif
    desc.computeFunction=[lib newFunctionWithName:@"probe"];
    if(!desc.computeFunction)return fail("entry");
    auto archive=[device newBinaryArchiveWithDescriptor:cfg error:&err];
    if(!archive)return fail("archive",err);
    if(build){
        if(![archive addComputePipelineFunctionsWithDescriptor:desc error:&err] ||
           ![archive serializeToURL:url(argv[3]) error:&err])return fail("export",err);
        return 0;
    }
    desc.binaryArchives=@[archive];
    auto pipe=[device newComputePipelineStateWithDescriptor:desc
               options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&err];
    if(!pipe){fprintf(stderr,"strict pipeline rejected domain=%s code=%ld\n",
                      err.domain.UTF8String,(long)err.code);return 2;}
    if(pipe.threadExecutionWidth!=32 || pipe.maxTotalThreadsPerThreadgroup<64)return fail("SIMD geometry");
    constexpr unsigned n=259;
    auto x=[device newBufferWithLength:16*n options:MTLResourceStorageModeShared];
    auto y=[device newBufferWithLength:4*(n+32) options:MTLResourceStorageModeShared];
    if(!x || !y || fread(x.contents,16,n,stdin)!=n || getchar()!=EOF || ferror(stdin))
        return fail("input");
    memset(y.contents,0xa5,y.length);
    auto queue=[device newCommandQueue];
    auto cmd=[queue commandBuffer];
    auto enc=[cmd computeCommandEncoder];
    if(!enc)return fail("encoder");
    [enc setComputePipelineState:pipe];
    [enc setBuffer:x offset:0 atIndex:0];
    [enc setBuffer:y offset:64 atIndex:1];
    [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
    [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
    if(cmd.status!=MTLCommandBufferStatusCompleted)return fail("execution",cmd.error);
    auto data=static_cast<uint32_t*>(y.contents);
    for(unsigned i=0;i<16;i++)
        if(data[i]!=0xa5a5a5a5 || data[n+16+i]!=0xa5a5a5a5)return fail("guard");
    fprintf(stderr,"%s strict hit SIMD=%lu rows=%u guards=32\n",device.name.UTF8String,
            (unsigned long)pipe.threadExecutionWidth,n);
    return fwrite(data+16,4,n,stdout)==n?0:1;
}}
