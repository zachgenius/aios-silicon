// Archive our own Qwen projection using only public Metal APIs.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
int main(void) { @autoreleasepool {
    NSError *err = nil;
    id<MTLDevice> gpu = MTLCreateSystemDefaultDevice();
    if (!gpu) { fprintf(stderr,"No Metal device\n"); return 1; }
    NSString *src = [NSString stringWithContentsOfFile:@"experiments/projection/project.metal"
        encoding:NSUTF8StringEncoding error:&err];
    if (!src) { NSLog(@"%@",err); return 2; }
    id<MTLLibrary> lib = [gpu newLibraryWithSource:src options:nil error:&err];
    if (!lib) { NSLog(@"%@",err); return 3; }
    MTLComputePipelineDescriptor *desc = [MTLComputePipelineDescriptor new];
    desc.computeFunction = [lib newFunctionWithName:@"project"];
    if (!desc.computeFunction) return 4;
    id<MTLBinaryArchive> arc = [gpu newBinaryArchiveWithDescriptor:[MTLBinaryArchiveDescriptor new] error:&err];
    NSURL *url = [NSURL fileURLWithPath:@"build/projection.archive"];
    if (!arc || ![arc addComputePipelineFunctionsWithDescriptor:desc error:&err] ||
        ![arc serializeToURL:url error:&err]) { NSLog(@"%@",err); return 5; }
    printf("compiled %s\n",gpu.name.UTF8String);
    return 0;
} }
