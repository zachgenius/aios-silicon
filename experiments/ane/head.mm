#include "runtime.hpp"
#import <Metal/Metal.h>
#include <arm_neon.h>
#include <cstring>
#include <fstream>
#include <unistd.h>
#include <memory>
#include <string>

#include "fixture.hpp"
namespace {
struct Phases {
    Timestamp::time_point t[4];
    void mark(int i){ t[i]=Timestamp::now(); }
    double elapsed(int i,int j) const {
        return std::chrono::duration<double,std::micro>(t[j]-t[i]).count();
    }
    void report(const char* backend,int i) const {
        printf("phase %s %d %.3f %.3f %.3f %.3f\n",backend,i,elapsed(0,1),elapsed(1,2),
               elapsed(2,3),elapsed(0,3));
    }
};
// A single ARM64 thread reads and writes host buffers directly. Each vector
// holds four columns, with FP32 accumulation over the 1,024 input channels.
struct CPU {
    const Weights& w;
    std::vector<float> result=std::vector<float>(H*N);
    explicit CPU(const Weights& weights):w(weights) {
        printf("E56 CPU=ARM64_NEON threads=1 FP16 operands FP32 output\n");
    }
    const std::vector<float>& operator()(const Input& x,int trial=-1) {
        Phases span;
        span.mark(1);
        for(unsigned row=0;row<H;++row) {
            float32x4_t acc[N/4]={};
            for(unsigned k=0;k<D;++k) {
                float weight=w[row*D+k];
                for(unsigned j=0;j<N/4;++j) {
                    auto values=vcvt_f32_f16(vld1_f16(x.data()+k*N+4*j));
                    acc[j]=vfmaq_n_f32(acc[j],values,weight);
                }
            }
            for(unsigned j=0;j<N/4;++j)
                vst1q_f32(result.data()+row*N+4*j,acc[j]);
        }
        span.mark(2);
        span.t[0]=span.t[1];
        span.t[3]=span.t[2];
        if(trial>=0) span.report("CPU",trial);
        return result;
    }
};

struct Device {
    std::vector<float> result=std::vector<float>(H*N);
    id<MTLDevice> gpu=MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue=[gpu newCommandQueue];
    id<MTLComputePipelineState> pipeline;
    id<MTLBuffer> weights;
    id<MTLBuffer> a,b;
    explicit Device(const Weights& w) {
        NSError* err=nil;
        auto text=@"#include <metal_stdlib>\nusing namespace metal;\n"
                   "kernel void head(device const half *w,device const half *x,device float *y,"
                   "uint t [[thread_position_in_grid]]) { float z=0;"
                   "for(uint k=0;k<1024;++k) z+=float(w[t/64*1024+k])*float(x[k*64+t%64]); y[t]=z; }";
        auto lib=[gpu newLibraryWithSource:text options:nil error:&err];
        auto fn=[lib newFunctionWithName:@"head"];
        if (!fn) NSLog(@"%@",err);
        require(fn!=nil,@"head kernel");
        pipeline=[gpu newComputePipelineStateWithFunction:fn error:&err];
        weights=[gpu newBufferWithBytes:w.data() length:sizeof w options:MTLResourceStorageModeShared];
        require(pipeline && weights && queue,@"Metal setup");
        a=[gpu newBufferWithLength:sizeof(Input) options:MTLResourceStorageModeShared];
        b=[gpu newBufferWithLength:H*N*sizeof(float) options:MTLResourceStorageModeShared];
        require(a && b && a.length==sizeof(Input) && b.length==H*N*sizeof(float) &&
                weights.length==sizeof(Weights),@"Metal buffers");
        printf("E51 GPU=%s FP16 operands FP32 output\n",gpu.name.UTF8String);
    }
    const std::vector<float>& operator()(const Input& x,int trial=-1) {
        Phases span;
        span.mark(0);
        memcpy(a.contents,x.data(),sizeof x);
        span.mark(1);
        const NSUInteger bytes=result.size()*sizeof(float);

        auto cmd=[queue commandBuffer];
        auto e=[cmd computeCommandEncoder];
        require(a && b && e && a.length==sizeof(Input) && b.length==bytes && weights.length==sizeof(Weights),@"Metal buffers");
        [e setComputePipelineState:pipeline];
        [e setBuffer:weights offset:0 atIndex:0];
        [e setBuffer:a offset:0 atIndex:1];
        [e setBuffer:b offset:0 atIndex:2];
        [e dispatchThreads:MTLSizeMake(H*N,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [e endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        require(cmd.status==MTLCommandBufferStatusCompleted,@"Metal completion",cmd.error);
        span.mark(2);
        memcpy(result.data(),b.contents,bytes);
        span.mark(3);
        if(trial>=0) span.report("Metal",trial);
        return result;
    }
};

int runHead(bool useANE,bool useCPU,bool scaled,bool measure) {
    NSString *tag=nil;
    if (auto root=std::getenv("AIOS_PLACEMENT_ROOT")) {
        require(useANE && !measure && H==2048 && scaled && !chdir(root),@"untimed projection directory");
        tag=[@"aios-" stringByAppendingString:NSUUID.UUID.UUIDString];
        printf("E56 query PID=%d evaluations=3 generator=%s\n",getpid(),tag.UTF8String);
        fflush(stdout);
    }
    auto fixture=std::make_unique<Fixture>();
    auto& f=*fixture;
    std::ifstream in(H==128?"build/ane/head.bin":"build/ane/query.bin",std::ios::binary);
    in.read(reinterpret_cast<char*>(&f),sizeof f);
    require(in && in.peek()==EOF,@"head fixture");
    Input basis{};
    for (unsigned i=0;i<N;++i) basis[(i*16+i%16)*N+i]=1;
    auto sparse=reference(f.w,basis);
    auto dense=reference(f.w,f.dense);
    require(compare("FP16_cast",dense,f.original,.001),@"casting error");
    double scale=scaled?1024.:1.;
    for (auto& weight:f.w) {
        double original=weight;
        weight=static_cast<__fp16>(original*scale);
        require(std::isfinite(double(weight)) && double(weight)/scale==original,@"lossless tile scale");
    }
    printf("E51 weight_scale=%.0f exact_weight_recovery=%zu\n",scale,f.w.size());
    auto recover=[scale](const auto& values) {
        Reference result(H*N);
        for (unsigned i=0;i<result.size();++i) result[i]=double(values[i])/scale;
        return result;
    };
    if (!useANE) {
        auto checkDevice=[&](auto& device,const char* name) {
            auto first=device(basis);
            require(compare(useCPU?"CPU_basis":"Metal_basis",recover(first),sparse,0),@"basis");
            require(compare(useCPU?"CPU_dense":"Metal_dense",recover(device(f.dense)),dense,.0001),@"dense");
            require(first==device(basis),@"basis reuse");
            if(measure) {
                // Explicit copy of the warm result. Device calls reuse their output storage.
                const std::vector<float> control=device(f.dense);
                for(int i=0;i<15;++i) @autoreleasepool {
                    const auto& got=device(f.dense,i);
                    require(!std::memcmp(control.data(),got.data(),control.size()*sizeof(float)),
                            @"dense repeat drift");
                }
            }
            printf("E51 %s PASS repeated basis identical\n",name);
        };
        if(useCPU) { CPU cpu(f.w); checkDevice(cpu,"CPU"); }
        else { Device gpu(f.w); checkDevice(gpu,"Metal"); }
        return 0;
    }
    id model=prepare(f.w,H==128?@"experiments/ane/head.mil":@"experiments/ane/query.mil",tag);
    Surface<Input> a;
    Surface<Output> b;
    id req=[NSClassFromString(@"_ANERequest") requestWithInputs:@[a.wrapper] inputIndices:@[@0]
        outputs:@[b.wrapper] outputIndices:@[@0] weightsBuffer:nil perfStats:nil procedureIndex:@0];
    require(req,@"ANE head request");
    printf("E51 API=%s FP16 operands and output\n",NSStringFromClass([model class]).UTF8String);
    NSError* err=nil;
    auto storage=std::make_unique<std::array<Output,3>>();
    auto& [first,out,last]=*storage;
    for (int step=0;step<3;++step) {
        a.transfer(step==1?f.dense:basis,false);
        BOOL ok=[model evaluateWithQoS:QOS_CLASS_DEFAULT options:@{} request:req error:&err];
        require(ok,@"head evaluation",err);
        b.transfer(step==0?first:(step==1?out:last),true);
    }
    if(measure) {
        auto tmp=std::make_unique<Output>();
        for(int i=-1;i<15;++i) @autoreleasepool {
            Phases span;
            span.mark(0);
            a.transfer(f.dense,false);
            span.mark(1);
            BOOL pass=[model evaluateWithQoS:QOS_CLASS_DEFAULT options:@{} request:req error:&err];
            span.mark(2);
            require(pass,@"timed evaluation",err);
            b.transfer(*tmp,true);
            span.mark(3);
            require(!std::memcmp(tmp->data(),out.data(),sizeof(Output)),@"ANE repeat drift");
            if(i>=0) span.report("ANE",i);
        }
    }
    BOOL ok=[model unloadWithQoS:QOS_CLASS_DEFAULT error:&err];
    require(ok,@"head unload",err);
    auto got=recover(first);
    unsigned tiny=0,normal=0,zeros=0;
    for (unsigned i=0;i<got.size();++i) if (got[i]!=sparse[i]) {
        if (std::abs(sparse[i])<0x1p-14) ++tiny;
        else ++normal;
        zeros+=got[i]==0;
    }
    printf("E51 basis mismatches tiny=%u normal=%u rounded_zero=%u repeat=%d\n",
           tiny,normal,zeros,int(first==last));
    bool exact=compare("ANE_basis",got,sparse,0);
    bool close=compare("ANE_dense",recover(out),dense,.01);
    require(first==last,@"ANE reuse");
    require(exact && close,@"ANE projection accuracy");
    printf("E51 ANE runtime PASS repeated basis identical, physical placement unverified\n");
    return 0;
}
}

int main(int argc,char** argv) { @autoreleasepool {
    bool ane=argc>=2 && std::string(argv[1])=="--ane";
    bool cpu=argc>=2 && std::string(argv[1])=="--cpu";
    bool scaled=argc>=2 && std::string(argv[argc-1])=="--scaled";
    require(argc==1+int(ane)+int(cpu)+int(scaled),@"usage: head [--ane|--cpu] [--scaled]");
    @try { return runHead(ane,cpu,scaled,std::getenv("AIOS_PROJECTION_TIMING") && std::string(std::getenv("AIOS_PROJECTION_TIMING"))=="1"); }
    @catch (NSException* e) { NSLog(@"head exception %@",e); return 2; }
} }
