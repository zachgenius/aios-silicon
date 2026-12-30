#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>

int main(int argc,char** argv){@autoreleasepool {
    auto gpu=MTLCreateSystemDefaultDevice();
    if(!gpu || !gpu.hasUnifiedMemory)return 1;
    if(argc==1){
        fprintf(stderr,"Metal %s\n",gpu.name.UTF8String);
        printf("[[gpu]]\nid = \"apple\"\nvendor = \"apple\"\nisa = \"metal\"\n"
               "memory = \"unified\"\naccess = \"metal\"\nwidth = 32\n");
        return 0;
    }
    if(argc!=4)return 2;
    NSError* error=nil;
    auto source=[NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&error];
    auto lib=[gpu newLibraryWithSource:source options:nil error:&error];
    auto fn=[lib newFunctionWithName:@"project"];
    auto pipeline=fn?[gpu newComputePipelineStateWithFunction:fn error:&error]:nil;
    if(!pipeline || pipeline.threadExecutionWidth!=32){
        NSLog(@"pipeline or SIMD width mismatch %@",error);return 3;
    }
    auto data=[NSData dataWithContentsOfFile:@(argv[2])];
    auto expected=[NSData dataWithContentsOfFile:@(argv[3])];
    if(data.length!=(38*513+37)*4 || expected.length!=data.length)return 4;
    auto buffer=[gpu newBufferWithBytes:data.bytes length:data.length options:MTLResourceStorageModeShared];
    auto queue=[gpu newCommandQueue];
    auto cmd=[queue commandBuffer];
    auto e=[cmd computeCommandEncoder];
    if(!e || !buffer)return 5;
    [e setComputePipelineState:pipeline];
    [e setBuffer:buffer offset:0 atIndex:0];
    [e dispatchThreadgroups:MTLSizeMake(37,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
    [e endEncoding];[cmd commit];[cmd waitUntilCompleted];
    if(cmd.status!=MTLCommandBufferStatusCompleted || memcmp(buffer.contents,expected.bytes,data.length))return 6;
    printf("PASS Metal %s 37x513 width=%lu exact output and inputs\n",gpu.name.UTF8String,(unsigned long)pipeline.threadExecutionWidth);
    return 0;
}}
