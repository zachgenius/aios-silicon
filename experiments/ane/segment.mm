#include "fixture.hpp"
#import <Metal/Metal.h>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>

namespace {
using Buffer=id<MTLBuffer>;
using Pipeline=id<MTLComputePipelineState>;
using Cmd=id<MTLCommandBuffer>;
using Encoder=id<MTLComputeCommandEncoder>;
using Vec=std::vector<float>;

struct Segment {
    id<MTLDevice> gpu=MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue=[gpu newCommandQueue];
    Pipeline producer,tile,restore,expand;
    Buffer src,x,w,wide,narrow,dst;
    id model=nil,req=nil;
    std::unique_ptr<Surface<Input>> a;
    std::unique_ptr<Surface<Output>> b;

    explicit Segment(const Weights& weights,bool ane) {
        require(gpu && queue,@"Metal");
        NSError* error=nil;
        auto source=[NSString stringWithContentsOfFile:@"experiments/ane/segment.metal"
                                              encoding:NSUTF8StringEncoding error:&error];
        require(source!=nil,@"shader source",error);
        auto lib=[gpu newLibraryWithSource:source options:nil error:&error];
        require(lib!=nil,@"segment shader",error);
        auto pipe=[&](NSString* name) {
            NSError* err=nil;
            auto pipeline=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&err];
            require(pipeline && pipeline.threadExecutionWidth==32,name,err);
            return pipeline;
        };
        producer=pipe(@"produce"); tile=pipe(@"tiled");
        restore=pipe(@"recover_float"); expand=pipe(@"recover_half");
        auto alloc=[&](size_t bytes) {
            auto buf=[gpu newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            require(buf!=nil,@"buffer");
            return buf;
        };
        src=alloc(D*N*4); x=alloc(sizeof(Input)); wide=alloc(H*N*4);
        narrow=alloc(sizeof(Output)); dst=alloc(H*N*4); w=alloc(sizeof weights);
        memcpy(w.contents,weights.data(),sizeof weights);
        printf("E58 %s FP32 boundaries 1024x64 -> 2048x64\n",gpu.name.UTF8String);
        if(ane) {
            model=prepare(weights,@"experiments/ane/query.mil");
            a=std::make_unique<Surface<Input>>(); b=std::make_unique<Surface<Output>>();
            req=[NSClassFromString(@"_ANERequest") requestWithInputs:@[a->wrapper] inputIndices:@[@0]
                 outputs:@[b->wrapper] outputIndices:@[@0] weightsBuffer:nil perfStats:nil procedureIndex:@0];
            require(req,@"request");
        }
    }
    void close() {
        if(!model) return;
        NSError* err=nil;
        BOOL ok=[model unloadWithQoS:QOS_CLASS_DEFAULT error:&err];
        require(ok,@"unload",err);
    }
    void submit(Cmd cmd,Encoder enc) {
        require(cmd && enc,@"encode");
        [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        require(cmd.status==MTLCommandBufferStatusCompleted,@"GPU wait",cmd.error);
    }
    void map(Encoder enc,Pipeline p,Buffer in,Buffer out,unsigned size) {
        [enc setComputePipelineState:p];
        [enc setBuffer:in offset:0 atIndex:0]; [enc setBuffer:out offset:0 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(size,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
    }
    double run(bool hybrid) {
        auto start=Timestamp::now();
        auto cmd=[queue commandBuffer];
        auto enc=[cmd computeCommandEncoder];
        map(enc,producer,src,x,D*N);
        if(hybrid) {
            submit(cmd,enc);
            a->transfer(*static_cast<Input*>(x.contents),false);
            NSError* err=nil;
            BOOL ok=[model evaluateWithQoS:QOS_CLASS_DEFAULT options:@{} request:req error:&err];
            require(ok,@"ANE evaluation",err);
            b->transfer(*static_cast<Output*>(narrow.contents),true);
            cmd=[queue commandBuffer]; enc=[cmd computeCommandEncoder];
            map(enc,expand,narrow,dst,H*N);
        } else {
            [enc setComputePipelineState:tile];
            [enc setBuffer:w offset:0 atIndex:0]; [enc setBuffer:x offset:0 atIndex:1];
            [enc setBuffer:wide offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(N/16,H/16,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            map(enc,restore,wide,dst,H*N);
        }
        submit(cmd,enc);
        return std::chrono::duration<double,std::micro>(Timestamp::now()-start).count();
    }
    void input(const Input& values) {
        std::copy(values.begin(),values.end(),static_cast<float*>(src.contents));
    }
    Vec output() {
        auto data=static_cast<float*>(dst.contents);
        return Vec(data,data+H*N);
    }
};

int experiment(bool measure) {
    auto f=std::make_unique<Fixture>();
    std::ifstream in("build/ane/query.bin",std::ios::binary);
    in.read(reinterpret_cast<char*>(f.get()),sizeof(Fixture));
    require(in && in.peek()==EOF,@"query fixture");
    Input basis{};
    for(unsigned i=0;i<N;++i) basis[(i*16+i%16)*N+i]=1;
    auto exact=reference(f->w,basis),dense=reference(f->w,f->dense);
    for(auto& v:f->w) {
        float orig=v; v=static_cast<__fp16>(orig*1024);
        require(std::isfinite(float(v)) && float(v)/1024==orig,@"scale");
    }
    Segment segment(f->w,true);
    Vec controls[2];
    for(bool h:{false,true}) {
        segment.input(basis); segment.run(h);
        require(compare(h?"hybrid_basis":"tile_basis",segment.output(),exact,0),@"basis");
        segment.input(f->dense); segment.run(h);
        controls[h]=segment.output();
        require(compare(h?"hybrid_dense":"tile_dense",controls[h],dense,h?.01:.0001),@"dense");
    }
    if(measure) {
        int group=0;
        for(bool h:{false,true,true,false}) {
            ++group;
            for(int i=-1;i<15;++i) @autoreleasepool {
                auto elapsed=segment.run(h);
                require(!memcmp(controls[h].data(),segment.dst.contents,H*N*4),@"repeat");
                if(i>=0) printf("segment %d %s %d %.3f\n",group,h?"hybrid":"tile",i,elapsed);
            }
        }
    }
    segment.close();
    printf("E58 %s PASS\n",measure?"timing":"correctness");
    return 0;
}
}
int main(int argc,char** argv) { @autoreleasepool {
    require(getenv("WITH_ANE") && std::string(getenv("WITH_ANE"))=="1",@"WITH_ANE=1 required");
    require(argc==1 || (argc==2 && std::string(argv[1])=="--measure"),@"usage");
    @try { return experiment(argc==2); }
    @catch(NSException* e){ NSLog(@"%@",e); return 2; }
} }
