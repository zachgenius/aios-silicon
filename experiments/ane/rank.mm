#import <Metal/Metal.h>
#include "rank.hpp"

// Same host layout as the ANE call, resident keys and a synchronous readback.
// One SIMD group computes one dot product. This is a control, not a tuned GEMM.
static void paired(Ranker& net){
    auto device=MTLCreateSystemDefaultDevice();
    auto queue=[device newCommandQueue];
    NSError* error=nil;
    auto lib=[device newLibraryWithSource:@R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void score(device const half* keys [[buffer(0)]],device const half* q [[buffer(1)]],
                  device half* y [[buffer(2)]],uint tid [[thread_position_in_grid]]){
    uint n=tid/32,lane=tid%32;
    float dot=0;
    for(uint i=lane;i<1024;i+=32)dot+=float(keys[(n/64)*1024+i])*float(q[i*64+n%64]);
    float total=simd_sum(dot);
    if(!lane)y[n]=half(total);
}
)MSL" options:nil error:&error];
    require(lib,@"score library",error);
    auto ps=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"score"] error:&error];
    require(ps && ps.threadExecutionWidth==32,@"score pipeline",error);
    auto keys=[device newBufferWithBytes:net.keys.data() length:sizeof(Keys) options:MTLResourceStorageModeShared];
    auto x=[device newBufferWithLength:sizeof(Queries) options:MTLResourceStorageModeShared];
    auto y=[device newBufferWithLength:sizeof(Rankings) options:MTLResourceStorageModeShared];
    require(queue && keys && x && y,@"score buffers");
    Rankings gpu,reference[2];
    using Clock=std::chrono::steady_clock;
    for(int i=-2;i<16;i++)for(int k=0;k<2;k++)@autoreleasepool{
        int route=(i+2+k)%2;
        auto start=Clock::now();
        if(route)net.evaluate();
        else{
            memcpy(x.contents,net.x.data(),sizeof(Queries));
            auto cmd=[queue commandBuffer];
            auto e=[cmd computeCommandEncoder];
            [e setComputePipelineState:ps];
            [e setBuffer:keys offset:0 atIndex:0];
            [e setBuffer:x offset:0 atIndex:1];
            [e setBuffer:y offset:0 atIndex:2];
            [e dispatchThreads:MTLSizeMake(32*128*64,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [e endEncoding];[cmd commit];[cmd waitUntilCompleted];
            require(cmd.status==MTLCommandBufferStatusCompleted,@"score execution",cmd.error);
            memcpy(gpu.data(),y.contents,sizeof gpu);
            for(auto v:gpu)require(std::isfinite(float(v)),@"gpu score");
        }
        double elapsed=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
        auto& result=route?net.y:gpu;
        if(i==-2)reference[route]=result;
        else require(result==reference[route],@"score repeat");
        if(i>=0)fprintf(stderr,"rank %d %d %.6f\n",i,route,elapsed);
    }
    require(fwrite(reference,sizeof reference,1,stdout)==1,@"scores");
}


int main(int argc,char** argv){
    @autoreleasepool{
        require(argc==2,@"mode");
        auto root=std::filesystem::canonical(argv[0]).parent_path();
        auto ranker=std::make_unique<Ranker>(root,true);
        loadArray(root/"queries.bin",ranker->x);
        if(std::string(argv[1])=="bench"){
            paired(*ranker);
            return 0;
        }
        Rankings first;
        for(int j=0;j<3;j++){
            ranker->evaluate();
            if(!j)first=ranker->y;
            else require(first==ranker->y,@"repeat");
        }
        if(std::string(argv[1])=="place")puts("rank PASS");
        else require(fwrite(first.data(),sizeof first,1,stdout)==1,@"output");
    }
}
