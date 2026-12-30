// E188. Probe the actual deployment. Never fall back to a runtime compiler.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <filesystem>
#include <cstdio>
using namespace std;
int main(int argc,char** argv){
    @autoreleasepool{
        if(argc!=2)return 1;
        auto device=MTLCreateSystemDefaultDevice();
        if(![device.name isEqualToString:@"Apple M3 Max"])return 1;
        size_t count=0,ready=0,hit=0;
        for(auto& f:filesystem::directory_iterator(argv[1]))@autoreleasepool{
            if(f.path().extension()!=".archive")continue;
            auto file=f.path();
            auto name=file.stem().string();
            if(!name.starts_with("step") && !name.starts_with("nativestep"))continue;
            auto url=[](const auto& path){
                return [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
            };
            auto cfg=[MTLBinaryArchiveDescriptor new];
            cfg.url=url(file);
            NSError* error=nil;
            auto archive=[device newBinaryArchiveWithDescriptor:cfg error:&error];
            auto lib=[device newLibraryWithURL:url(file.replace_extension(".metallib")) error:&error];
            if(!archive || !lib)return 1;
            auto desc=[MTLComputePipelineDescriptor new];
            desc.computeFunction=[lib newFunctionWithName:@"probe"];
            desc.binaryArchives=@[archive];
            auto create=[&](){
                NSError* err=nil;
                return [device newComputePipelineStateWithDescriptor:desc
                        options:MTLPipelineOptionFailOnBinaryArchiveMiss reflection:nil error:&err];
            };
            auto direct=create();
            if(!direct)return 1;
            desc.supportIndirectCommandBuffers=YES;
            auto indirect=create();
            printf("%s direct_support=%d indirect_strict=%d\n",name.c_str(),
                   int(direct.supportIndirectCommandBuffers),int(indirect && indirect.supportIndirectCommandBuffers));
            count++;
            ready+=direct.supportIndirectCommandBuffers;
            hit+=indirect && indirect.supportIndirectCommandBuffers;
        }
        printf("Apple M3 Max archives=%zu default_support=%zu indirect_strict=%zu\n",count,ready,hit);
        return count?0:1;
    }
}
