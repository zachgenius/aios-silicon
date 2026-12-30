// Independent assignment jobs. No access to model scratch, KV or token tape.
#include "rank.hpp"
#import <QuartzCore/CABase.h>
struct Companion {
    Ranker net;
    Queries queries;
    Buffer x,y,keys;
    Pipe pipe;
    unsigned route=0,ticket=0,completed=0;
    bool armed=false;
    double begin=0,end=0;
    explicit Companion(id<MTLDevice> device,const filesystem::path& root):net(root,true,[@"aios-" stringByAppendingString:NSUUID.UUID.UUIDString]){
        loadArray(root/"queries.bin",queries);
        NSError* err=nil;
        auto lib=[device newLibraryWithSource:@R"MSL(
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
kernel void rankTile(device half* w [[buffer(0)]],device half* x [[buffer(1)]],
                     device half* y [[buffer(2)]],uint i [[thread_position_in_grid]]){
    uint tile=i/32,row=tile/8*8,col=tile%8*8;
    simdgroup_float8x8 sum=make_filled_simdgroup_matrix<float,8>(0.f);
    for(uint j=0;j<1024;j+=8){
        simdgroup_half8x8 a,b;
        simdgroup_load(a,w+row*1024+j,1024);
        simdgroup_load(b,x+j*64+col,64);
        simdgroup_multiply_accumulate(sum,a,b,sum);
    }
    simdgroup_half8x8 v;
    v.thread_elements()[0]=half(sum.thread_elements()[0]);
    v.thread_elements()[1]=half(sum.thread_elements()[1]);
    simdgroup_store(v,y+row*64+col,64);
}
)MSL" options:nil error:&err];
        require(lib,@"rank tile",err);
        pipe=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"rankTile"] error:&err];
        require(pipe && pipe.threadExecutionWidth==32,@"rank pipeline",err);
        keys=[device newBufferWithBytes:net.keys.data() length:sizeof(Keys) options:MTLResourceStorageModeShared];
        x=[device newBufferWithLength:sizeof(Queries) options:MTLResourceStorageModeShared];
        y=[device newBufferWithLength:sizeof(Rankings) options:MTLResourceStorageModeShared];
        require(keys && x && y,@"rank allocation");
    }
    void run(id<MTLCommandBuffer> cmd){
        check(armed && ticket==completed+1 && route<3,"rank generation");
        armed=false;
        if(route!=2)[cmd waitUntilCompleted];
        begin=CACurrentMediaTime();
        // Alternate the query columns on each job to detect stale reads.
        unsigned shift=ticket%2;
        for(unsigned j=0;j<1024;j++){
            auto src=queries.data()+j*64,dst=net.x.data()+j*64;
            memcpy(dst,src+shift,(64-shift)*2);
            if(shift)memcpy(dst+63,src,2);
        }
        if(route==0){
            memcpy(x.contents,net.x.data(),sizeof queries);
            auto work=[cmd.commandQueue commandBuffer];
            auto e=[work computeCommandEncoder];
            [e setComputePipelineState:pipe];
            [e setBuffer:keys offset:0 atIndex:0];
            [e setBuffer:x offset:0 atIndex:1];
            [e setBuffer:y offset:0 atIndex:2];
            [e dispatchThreads:MTLSizeMake(128*32,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [e endEncoding];[work commit];[work waitUntilCompleted];
            check(work.status==MTLCommandBufferStatusCompleted,"rank tile");
            memcpy(net.y.data(),y.contents,sizeof net.y);
            for(auto v:net.y)check(isfinite(float(v)),"scores");
        }else net.evaluate();
        end=CACurrentMediaTime();
        completed=ticket;
    }
};
static Companion* companion=nullptr;
